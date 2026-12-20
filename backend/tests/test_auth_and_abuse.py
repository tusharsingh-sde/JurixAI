import os
import sys
import unittest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

# Ensure backend can be imported
sys.path.insert(0, os.path.abspath('backend'))
import backend
from backend import app, limiter

class TestAuthAndAbuse(unittest.TestCase):
    def setUp(self):
        limiter.reset()
        backend._user_rate_buckets.clear()
        backend.reset_global_daily_counter()
        backend.reset_dead_models()
        self.client = TestClient(app)

    def test_signup_short_password_returns_422(self):
        """Signup with password under 8 characters must return 422."""
        resp = self.client.post("/signup", json={
            "email": "valid@example.com",
            "password": "short"
        })
        self.assertEqual(resp.status_code, 422)

    def test_signup_overlong_password_returns_422(self):
        """Signup with password over 128 characters must return 422 to prevent DoS."""
        resp = self.client.post("/signup", json={
            "email": "valid@example.com",
            "password": "A" * 129
        })
        self.assertEqual(resp.status_code, 422)

    def test_signup_invalid_email_returns_422(self):
        """Signup with malformed email must return 422."""
        resp = self.client.post("/signup", json={
            "email": "not-an-email",
            "password": "ValidPassword123"
        })
        self.assertEqual(resp.status_code, 422)

    def test_login_wrong_password_returns_401_without_leaks(self):
        """Invalid credentials must return 401 with generic error message."""
        mock_auth_client = MagicMock()
        mock_auth_client.auth.sign_in_with_password.side_effect = Exception("Supabase Auth API internal error stack trace")
        with patch("backend._new_auth_client", return_value=mock_auth_client):
            resp = self.client.post("/login", json={
                "email": "user@example.com",
                "password": "WrongPassword123"
            })
            self.assertEqual(resp.status_code, 401)
            self.assertEqual(resp.json()["detail"], "Invalid email or password.")
            self.assertNotIn("stack trace", resp.text.lower())

    def test_signup_rate_limit_and_anti_spoofing(self):
        """Signup enforces 5/hour per IP; uses standard signup (no auto-confirm) and prevents spoofing."""
        mock_auth_client = MagicMock()
        mock_auth_client.auth.sign_up.return_value = MagicMock(user=MagicMock(id="user-123"))

        with patch("backend._new_auth_client", return_value=mock_auth_client), \
             patch("backend.supabase_admin.auth.admin.create_user") as mock_admin_create:

            # First 5 signups should succeed
            for i in range(5):
                resp = self.client.post(
                    "/signup",
                    json={"email": f"user{i}@example.com", "password": "SecurePassword123!"},
                    headers={"X-Forwarded-For": f"198.51.100.{i}"}  # Spoofed headers
                )
                self.assertEqual(resp.status_code, 200, f"Attempt {i+1} failed: {resp.text}")
                self.assertIn("verify your account", resp.json()["message"].lower())

            # Verify admin create_user (email_confirm=True) was NEVER called (pre-hijacking defense)
            mock_admin_create.assert_not_called()

            # 6th attempt must be rejected with 429 Too Many Requests
            resp6 = self.client.post(
                "/signup",
                json={"email": "user5@example.com", "password": "SecurePassword123!"},
                headers={"X-Forwarded-For": "198.51.100.99"}
            )
            self.assertEqual(resp6.status_code, 429, "6th signup attempt must return 429 Too Many Requests")

    def test_fake_token_flood_blocked_by_ip_shield(self):
        """Random fake Bearer tokens must NOT bypass rate limiting; outer IP limiter catches them at 20/min."""
        # 20 requests with different fake Bearer tokens from same IP
        for i in range(20):
            resp = self.client.post(
                "/upload",
                headers={"Authorization": f"Bearer fake-token-{i}"},
                files={"file": ("test.txt", b"hello world", "text/plain")}
            )
            self.assertEqual(resp.status_code, 401)

        # 21st attempt must be rejected by outer IP rate limiter with 429 before reaching auth
        resp21 = self.client.post(
            "/upload",
            headers={"Authorization": "Bearer fake-token-21"},
            files={"file": ("test.txt", b"hello world", "text/plain")}
        )
        self.assertEqual(resp21.status_code, 429, "21st upload attempt from same IP must be 429")

    def test_verified_user_rate_limit(self):
        """Authenticated user cannot exceed user-level rate limit (10/min for upload)."""
        mock_user = MagicMock()
        mock_user.id = "00000000-0000-0000-0000-000000000001"
        mock_user.email = "test@example.com"

        app.dependency_overrides[backend.get_current_user] = lambda: mock_user
        try:
            with patch("backend.extract_document_text_sync", return_value=("Sample extracted text", False)):
                # Send 10 valid uploads
                for i in range(10):
                    resp = self.client.post(
                        "/upload",
                        headers={"Authorization": "Bearer valid-token"},
                        files={"file": ("test.pdf", b"%PDF-1.4 legal document", "application/pdf")}
                    )
                    self.assertEqual(resp.status_code, 200, f"Upload {i+1} failed: {resp.text}")

                # 11th request must trigger user rate limit (429)
                resp11 = self.client.post(
                    "/upload",
                    headers={"Authorization": "Bearer valid-token"},
                    files={"file": ("test.pdf", b"%PDF-1.4 legal document", "application/pdf")}
                )
                self.assertEqual(resp11.status_code, 429)
                self.assertIn("Rate limit exceeded (10 requests per 60s)", resp11.json()["detail"])
        finally:
            app.dependency_overrides.pop(backend.get_current_user, None)

    def test_guest_chat_works_without_db_writes(self):
        """POST /chat without token returns 200, session_id is None, guest is True, and 0 DB queries."""
        with patch("backend.supabase.table") as mock_table, \
             patch("backend.invoke_gemini", return_value="Here is legal guidance."):
            app.state.db = MagicMock()
            app.state.db.similarity_search_with_score.return_value = []

            resp = self.client.post("/chat", json={
                "message": "What is the penalty for simple theft under BNS?"
            })
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertIsNone(data["session_id"])
            self.assertTrue(data["guest"])
            self.assertEqual(data["reply"], "Here is legal guidance.")
            mock_table.assert_not_called()

    def test_guest_followup_and_doc_context_injected_safely(self):
        """Guest history and document text are injected into prompt and HTML/XML tags are escaped."""
        captured_prompts = []
        def fake_invoke(prompt, *args, **kwargs):
            captured_prompts.append(prompt)
            return "Analysis response"

        with patch("backend.supabase.table") as mock_table, \
             patch("backend.invoke_gemini", side_effect=fake_invoke):
            app.state.db = MagicMock()
            app.state.db.similarity_search_with_score.return_value = []

            resp = self.client.post("/chat", json={
                "message": "Can they arrest me <script>alert(1)</script>?",
                "document_text": "FIR Details: Section 302 <breakout>",
                "document_name": "FIR <1>.pdf",
                "guest_history": [
                    {"role": "User", "content": "I got a notice <tag>"},
                    {"role": "JurixAI", "content": "Notice under section 41A <tag>"}
                ]
            })
            self.assertEqual(resp.status_code, 200)
            mock_table.assert_not_called()

            prompt = captured_prompts[0]
            # Verify history was injected
            self.assertIn("User: I got a notice &lt;tag&gt;", prompt)
            self.assertIn("JurixAI: Notice under section 41A &lt;tag&gt;", prompt)
            # Verify document was injected
            self.assertIn("USER UPLOADED DOCUMENT (FIR &lt;1&gt;.pdf):", prompt)
            self.assertIn("FIR Details: Section 302 &lt;breakout&gt;", prompt)
            # Verify user message was escaped
            self.assertIn("Can they arrest me &lt;script&gt;alert(1)&lt;/script&gt;?", prompt)

    def test_invalid_or_stale_token_strictly_returns_401(self):
        """Invalid or stale token must return 401 on /chat and /upload, never falling back to guest."""
        # /chat with bad token
        resp_chat = self.client.post(
            "/chat",
            headers={"Authorization": "Bearer bad-expired-token"},
            json={"message": "Help me"}
        )
        self.assertEqual(resp_chat.status_code, 401)
        self.assertIn("Invalid or expired token", resp_chat.json()["detail"])

        # /upload with bad token
        resp_upload = self.client.post(
            "/upload",
            headers={"Authorization": "Bearer bad-expired-token"},
            files={"file": ("test.pdf", b"%PDF-1.4 sample", "application/pdf")}
        )
        self.assertEqual(resp_upload.status_code, 401)
        self.assertIn("Invalid or expired token", resp_upload.json()["detail"])

    def test_tighter_guest_rate_limits(self):
        """Unauthenticated guests have 3 req/hour cap on /upload and 5 req/10min cap on /chat."""
        # /upload guest cap: 3 allowed, 4th rejected with 429
        with patch("backend.extract_document_text_sync", return_value=("Doc text", False)):
            for i in range(3):
                resp = self.client.post(
                    "/upload",
                    files={"file": ("test.pdf", b"%PDF-1.4 sample", "application/pdf")}
                )
                self.assertEqual(resp.status_code, 200, f"Guest upload {i+1} failed: {resp.text}")

            resp_upload_4 = self.client.post(
                "/upload",
                files={"file": ("test.pdf", b"%PDF-1.4 sample", "application/pdf")}
            )
            self.assertEqual(resp_upload_4.status_code, 429)
            self.assertIn("Guest limit reached", resp_upload_4.json()["detail"])

        # Reset rate limiter for chat test
        limiter.reset()
        backend._user_rate_buckets.clear()
        backend.reset_global_daily_counter()

        # /chat guest cap: 5 allowed (GUEST_CHAT_PER_10MIN), 6th rejected with 429
        with patch("backend.invoke_gemini", return_value="Reply"):
            app.state.db = MagicMock()
            app.state.db.similarity_search_with_score.return_value = []
            for i in range(5):
                resp = self.client.post(
                    "/chat",
                    json={"message": f"Question {i+1}"}
                )
                self.assertEqual(resp.status_code, 200, f"Guest chat {i+1} failed: {resp.text}")

            resp_chat_6 = self.client.post(
                "/chat",
                json={"message": "Question 6"}
            )
            self.assertEqual(resp_chat_6.status_code, 429)
            self.assertIn("Guest limit reached. Please sign in for higher limits or try again later.", resp_chat_6.json()["detail"])

    def test_global_daily_kill_switch_blocks_chat_without_invoking_gemini(self):
        """When MAX_GLOBAL_DAILY_REQUESTS is reached, /chat returns 429 and invoke_gemini is never called."""
        with patch("backend.MAX_GLOBAL_DAILY_REQUESTS", 2), \
             patch("backend.invoke_gemini", return_value="AI Reply") as mock_gemini:
            app.state.db = MagicMock()
            app.state.db.similarity_search_with_score.return_value = []

            # 1st request succeeds
            r1 = self.client.post("/chat", json={"message": "Question 1"})
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(mock_gemini.call_count, 1)

            # 2nd request succeeds
            r2 = self.client.post("/chat", json={"message": "Question 2"})
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(mock_gemini.call_count, 2)

            # 3rd request hits global limit (2) and must immediately return 429
            r3 = self.client.post("/chat", json={"message": "Question 3"})
            self.assertEqual(r3.status_code, 429)
            self.assertIn(
                "JurixAI has reached its free daily usage limit due to high traffic. Please try again tomorrow.",
                r3.json()["detail"],
            )
            # Crucial verification: invoke_gemini was NOT called for the blocked request
            self.assertEqual(mock_gemini.call_count, 2)

    def test_global_daily_counter_resets_on_utc_date_rollover(self):
        """Global daily counter automatically resets when the UTC date advances."""
        from datetime import timedelta
        yesterday = backend._global_daily_date - timedelta(days=1)
        backend.reset_global_daily_counter(count=500, date=yesterday)

        with patch("backend.MAX_GLOBAL_DAILY_REQUESTS", 250), \
             patch("backend.invoke_gemini", return_value="AI Reply"):
            app.state.db = MagicMock()
            app.state.db.similarity_search_with_score.return_value = []

            resp = self.client.post("/chat", json={"message": "Question on new day"})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(backend._global_daily_count, 1)

    def test_guest_message_length_limit(self):
        """Guest messages > 1500 chars are rejected with 400, while authenticated users can send up to 4000."""
        with patch("backend.invoke_gemini", return_value="AI Reply"):
            app.state.db = MagicMock()
            app.state.db.similarity_search_with_score.return_value = []

            # Guest sending exactly 1500 characters succeeds
            resp_ok = self.client.post("/chat", json={"message": "A" * 1500})
            self.assertEqual(resp_ok.status_code, 200)

            # Guest sending 1501 characters is rejected with 400
            resp_too_long = self.client.post("/chat", json={"message": "A" * 1501})
            self.assertIn(resp_too_long.status_code, (400, 422))
            self.assertIn("Guest messages cannot exceed 1500 characters", resp_too_long.json()["detail"])

        # Authenticated user can send message > 1500 chars (up to MAX_MESSAGE_CHARS=4000)
        mock_user = MagicMock()
        mock_user.id = "00000000-0000-0000-0000-000000000001"
        mock_user.email = "authed@example.com"
        app.dependency_overrides[backend.get_current_user] = lambda: mock_user
        try:
            with patch("backend.supabase.table") as mock_table, \
                 patch("backend.invoke_gemini", return_value="AI Reply"):
                mock_table.return_value.insert.return_value.execute.return_value.data = [{"id": "new-sess-1"}]
                mock_table.return_value.select.return_value.eq.return_value.order.return_value.limit.return_value.execute.return_value.data = []
                app.state.db = MagicMock()
                app.state.db.similarity_search.return_value = []

                resp_auth = self.client.post(
                    "/chat",
                    headers={"Authorization": "Bearer valid-token"},
                    json={"message": "A" * 2000}
                )
                self.assertEqual(resp_auth.status_code, 200)
        finally:
            app.dependency_overrides.pop(backend.get_current_user, None)

    def test_gemini_model_max_output_tokens(self):
        """get_gemini_model configures max_output_tokens from GEMINI_MAX_OUTPUT_TOKENS."""
        model = backend.get_gemini_model("gemini-2.5-flash")
        self.assertEqual(model.max_output_tokens, backend.GEMINI_MAX_OUTPUT_TOKENS)

    def test_sessions_strictly_protected_for_guests(self):
        """GET /sessions without token returns 401/403, guest cannot view sessions."""
        resp = self.client.get("/sessions")
        self.assertIn(resp.status_code, (401, 403))

    def test_is_small_talk_classification(self):
        """is_small_talk returns True for greetings/acknowledgements and False for legal queries."""
        # True cases: short greetings, closings, acknowledgements under 5 words
        self.assertTrue(backend.is_small_talk("hi"))
        self.assertTrue(backend.is_small_talk("Hello JurixAI"))
        self.assertTrue(backend.is_small_talk("Namaste, kaise ho?"))
        self.assertTrue(backend.is_small_talk("thank you so much"))
        self.assertTrue(backend.is_small_talk("ok got it"))
        self.assertTrue(backend.is_small_talk("bye tc"))
        self.assertTrue(backend.is_small_talk("theek hai shukriya"))

        # False cases: contains legal keywords even if short
        self.assertFalse(backend.is_small_talk("hi what is bail"))
        self.assertFalse(backend.is_small_talk("FIR kaise darj karein?"))
        self.assertFalse(backend.is_small_talk("Section 138 notice"))
        self.assertFalse(backend.is_small_talk("police arrested my friend"))
        self.assertFalse(backend.is_small_talk("IPC 420 kya hai?"))
        self.assertFalse(backend.is_small_talk("consumer complaint process"))

        # False cases: longer than 5 words
        self.assertFalse(backend.is_small_talk("hello how are you doing today my friend"))
        # False cases: empty or whitespace
        self.assertFalse(backend.is_small_talk(""))
        self.assertFalse(backend.is_small_talk("   "))

    def test_chat_skips_rag_on_small_talk(self):
        """Small talk messages skip ChromaDB similarity_search completely and use minimal prompt."""
        captured_prompts = []
        with patch("backend.invoke_gemini", side_effect=lambda p: (captured_prompts.append(p), "Hello! How can I help?")[1]):
            mock_db = MagicMock()
            app.state.db = mock_db

            resp = self.client.post("/chat", json={"message": "hello jurixai"})
            self.assertEqual(resp.status_code, 200)

            # Verification: Chroma DB was NEVER queried for small talk
            mock_db.similarity_search.assert_not_called()

            # Verification: Minimal prompt was used (< 600 characters)
            self.assertEqual(len(captured_prompts), 1)
            self.assertLess(len(captured_prompts[0]), 600)
            self.assertIn("The user is greeting you", captured_prompts[0])

    def test_chat_performs_rag_on_legal_query(self):
        """Legal queries trigger ChromaDB similarity_search with RAG_TOP_K and full grounding prompt."""
        captured_prompts = []
        with patch("backend.invoke_gemini", side_effect=lambda p: (captured_prompts.append(p), "Here is legal guidance")[1]):
            mock_db = MagicMock()
            doc_mock = MagicMock(
                page_content="Section 436 CrPC deals with bailable offences.",
                metadata={"source": "CRPC.pdf"},
            )
            mock_db.similarity_search_with_score.return_value = [(doc_mock, 0.45)]
            app.state.db = mock_db

            resp = self.client.post("/chat", json={"message": "Can I get bail for bailable offence?"})
            self.assertEqual(resp.status_code, 200)

            # Verification: Chroma DB WAS queried with score using candidate pool k=RAG_CANDIDATE_K (default: 20)
            mock_db.similarity_search_with_score.assert_called_once()
            _, call_kwargs = mock_db.similarity_search_with_score.call_args
            self.assertEqual(call_kwargs["k"], backend.RAG_CANDIDATE_K)
            self.assertEqual(len(captured_prompts), 1)
            self.assertIn("LEGAL KNOWLEDGE BASE:", captured_prompts[0])
            self.assertIn("Section 436 CrPC deals with bailable offences.", captured_prompts[0])

    def test_chat_does_not_skip_rag_when_document_present(self):
        """When an uploaded document is present, even a greeting does NOT skip RAG/document pipeline."""
        captured_prompts = []
        with patch("backend.invoke_gemini", side_effect=lambda p: (captured_prompts.append(p), "Document review response")[1]):
            mock_db = MagicMock()
            mock_db.similarity_search_with_score.return_value = []
            app.state.db = mock_db

            resp = self.client.post("/chat", json={
                "message": "hello",
                "document_text": "This is a rental deed between landlord and tenant.",
                "document_name": "Rental_Agreement.pdf"
            })
            self.assertEqual(resp.status_code, 200)

            # Verification: Chroma similarity_search_with_score WAS called
            mock_db.similarity_search_with_score.assert_called_once()
            self.assertEqual(len(captured_prompts), 1)
            self.assertIn("<uploaded_document>", captured_prompts[0])
            self.assertIn("Rental_Agreement.pdf", captured_prompts[0])

    def test_guest_history_and_context_budget_truncation(self):
        """Guest history is capped to MAX_HISTORY_MESSAGES=4, 700 chars per message, doc text capped at MAX_DOC_CONTEXT_CHARS."""
        captured_prompts = []
        with patch("backend.invoke_gemini", side_effect=lambda p: (captured_prompts.append(p), "AI reply")[1]):
            mock_db = MagicMock()
            mock_db.similarity_search_with_score.return_value = []
            app.state.db = mock_db

            # Create 7 guest history items each 1000 chars long
            history_input = [
                {"role": "User", "content": f"Turn {i} " + ("X" * 1000)}
                for i in range(7)
            ]
            doc_cap = backend.MAX_DOC_CONTEXT_CHARS
            long_doc = "D" * (doc_cap + 5000)

            resp = self.client.post("/chat", json={
                "message": "Explain my legal notice",
                "guest_history": history_input,
                "document_text": long_doc,
                "document_name": "Notice.pdf"
            })
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(len(captured_prompts), 1)
            prompt = captured_prompts[0]

            # Only the last 4 turns (3, 4, 5, 6) should be present; older turns (0, 1, 2) omitted
            self.assertNotIn("Turn 0", prompt)
            self.assertNotIn("Turn 1", prompt)
            self.assertNotIn("Turn 2", prompt)
            self.assertIn("Turn 3", prompt)
            self.assertIn("Turn 6", prompt)

            # Each turn should be truncated to MAX_HISTORY_MSG_CHARS (700)
            # Thus "X" * 1000 should never appear intact
            self.assertNotIn("X" * 750, prompt)

            # Injected document text should be truncated to MAX_DOC_CONTEXT_CHARS (30000)
            self.assertNotIn("D" * (doc_cap + 500), prompt)
            self.assertIn("D" * doc_cap, prompt)

    def test_rag_context_capped_at_budget(self):
        """Concatenated ChromaDB context is capped at MAX_RAG_CONTEXT_CHARS=3500."""
        captured_prompts = []
        with patch("backend.invoke_gemini", side_effect=lambda p: (captured_prompts.append(p), "AI reply")[1]):
            mock_db = MagicMock()
            # Return 3 massive docs totaling 9000 chars within threshold
            mock_db.similarity_search_with_score.return_value = [
                (MagicMock(page_content="C" * 3000, metadata={"source": "BNS2023.pdf"}), 0.4),
                (MagicMock(page_content="C" * 3000, metadata={"source": "IPC.pdf"}), 0.5),
                (MagicMock(page_content="C" * 3000, metadata={"source": "BSA2023.pdf"}), 0.6),
            ]
            app.state.db = mock_db

            resp = self.client.post("/chat", json={"message": "Legal question on statute"})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(len(captured_prompts), 1)
            prompt = captured_prompts[0]

            # Context between <legal_context> tags must be exactly capped to MAX_RAG_CONTEXT_CHARS (3500)
            context_inside = prompt.split("<legal_context>\n")[1].split("\n</legal_context>")[0]
            self.assertEqual(len(context_inside), backend.MAX_RAG_CONTEXT_CHARS)
            self.assertNotIn("C" * 3600, prompt)
            self.assertIn("C" * 3000, prompt)

    def test_find_ungrounded_citations_catches_fake_and_passes_valid(self):
        """Deterministic citation verifier flags unverified sections across scripts and allows grounded ones."""
        allowed = (
            "Section 138 of the Negotiable Instruments Act applies to cheque dishonour within 15 days. "
            "318. Cheating under BNS 2023. Article 22 safeguards against arbitrary arrest. "
            "173. Information in cognizable cases (BNSS)."
        )

        # Fake citations absent from allowed context must be caught
        fake_reply = (
            "Under Section 80 CPC, Sec. 420, Article 370, धारा 318, and సెక్షన్ 999, "
            "or even Section 13 (prefix trap on 138) and IPC 500."
        )
        ungrounded = backend.find_ungrounded_citations(fake_reply, allowed)
        self.assertIn("Section 80", ungrounded)
        self.assertIn("Sec. 420", ungrounded)
        self.assertIn("Article 370", ungrounded)
        self.assertIn("Section 13", ungrounded)
        self.assertIn("IPC 500", ungrounded)
        self.assertIn("సెక్షన్ 999", ungrounded)
        # Base 318 IS in allowed ("318. Cheating") so धारा 318 passes
        self.assertNotIn("धारा 318", ungrounded)

        # Valid reply with grounded citations, enactment years, helplines, money, and numbered lists passes cleanly
        valid_reply = (
            "1. Under Section 138 of NI Act 1881 and Sec. 318(4) of BNS 2023, plus Article 22 and धारा 173 "
            "or సెక్షన్ 173, you are protected.\n"
            "2. For online fraud dial 1930, emergency 112, or NALSA 15100 regarding ₹66,400."
        )
        self.assertEqual(backend.find_ungrounded_citations(valid_reply, allowed), [])

    def test_abstention_gate_triggers_when_zero_passing_chunks_and_no_doc(self):
        """When DB returns only weak chunks above RAG_MAX_DISTANCE and no doc is attached, abstention prompt runs."""
        captured_prompts = []
        with patch("backend.invoke_gemini", side_effect=lambda p: (captured_prompts.append(p), "Honest abstention reply")[1]):
            mock_db = MagicMock()
            weak_doc = MagicMock(page_content="Unrelated GST note", metadata={"source": "payment of wages.pdf"})
            mock_db.similarity_search_with_score.return_value = [(weak_doc, 1.35)]
            app.state.db = mock_db

            resp = self.client.post("/chat", json={"message": "What is GST CGST turnover threshold?"})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["reply"], "Honest abstention reply")
            self.assertEqual(len(captured_prompts), 1)
            prompt = captured_prompts[0]
            self.assertIn("STRICT ABSTENTION RULES", prompt)
            self.assertIn("indiacode.nic.in", prompt)
            self.assertIn("15100", prompt)
            self.assertNotIn("LEGAL KNOWLEDGE BASE:", prompt)

    def test_uploaded_document_bypasses_abstention_gate(self):
        """Attached uploaded document bypasses DB abstention even when 0 DB chunks pass threshold."""
        captured_prompts = []
        with patch("backend.invoke_gemini", side_effect=lambda p: (captured_prompts.append(p), "Document analysis")[1]):
            mock_db = MagicMock()
            weak_doc = MagicMock(page_content="Weak unrelated match", metadata={"source": "IPC.pdf"})
            mock_db.similarity_search_with_score.return_value = [(weak_doc, 1.50)]
            app.state.db = mock_db

            resp = self.client.post("/chat", json={
                "message": "Summarize deadlines in this uploaded notice",
                "document_text": "Legal notice demanding Rs 66,400 within 15 days under Contract Act Section 73.",
                "document_name": "Notice.pdf",
            })
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(len(captured_prompts), 1)
            prompt = captured_prompts[0]
            self.assertNotIn("STRICT ABSTENTION RULES", prompt)
            self.assertIn("<uploaded_document>", prompt)
            self.assertIn("LEGAL KNOWLEDGE BASE:", prompt)

    def test_conditional_english_rag_rewrite(self):
        """Non-English/Hinglish legal queries rewrite to English for Chroma; Pure English skips rewrite; errors fail safe."""
        # Pure English skips rewrite
        self.assertFalse(backend._needs_english_rag_rewrite("What is the punishment for theft under BNS?"))
        self.assertFalse(backend._needs_english_rag_rewrite("Police refusing to register Zero FIR for ₹85,000 laptop"))

        # Hinglish and Indic scripts trigger rewrite
        self.assertTrue(backend._needs_english_rag_rewrite("Mera landlord deposit wapas nahi kar raha, kya karu?"))
        self.assertTrue(backend._needs_english_rag_rewrite("पुलिस मेरी एफआईआर दर्ज नहीं कर रही है"))
        self.assertTrue(backend._needs_english_rag_rewrite("నా ల్యాప్‌టాప్ దొంగిలించబడింది"))

        mock_db = MagicMock()
        doc_mock = MagicMock(page_content="173. Information in cognizable cases.", metadata={"source": "BNSS.pdf"})
        mock_db.similarity_search_with_score.return_value = [(doc_mock, 0.72)]
        app.state.db = mock_db

        # Call 1 = rewrite query, Call 2 = main legal reply
        with patch("backend.invoke_gemini", side_effect=[
            "police refusing FIR cognizable offence BNSS Section 173",
            "Under Section 173, police must register cognizable information.",
        ]):
            resp = self.client.post("/chat", json={"message": "Police meri FIR nahi likh rahi hai, kya karu?"})
            self.assertEqual(resp.status_code, 200)
            mock_db.similarity_search_with_score.assert_called_once()
            called_args, called_kwargs = mock_db.similarity_search_with_score.call_args
            self.assertIn("police refusing FIR cognizable offence BNSS Section 173", called_args[0])
            self.assertEqual(called_kwargs["k"], backend.RAG_CANDIDATE_K)

        # Fail-safe fallback to raw message if rewrite errors
        with patch("backend.invoke_gemini", side_effect=RuntimeError("temporary rewrite failure")):
            rag_q, rewritten = backend.rewrite_query_for_rag("Mera paisa wapas nahi mil raha")
            self.assertFalse(rewritten)
            self.assertEqual(rag_q, "Mera paisa wapas nahi mil raha")

    def test_citation_verifier_retries_once_and_falls_back_cleanly(self):
        """Ungrounded citation triggers at most 1 retry; if still ungrounded without doc, falls back to abstention."""
        mock_db = MagicMock()
        doc_mock = MagicMock(page_content="Model Tenancy Act security deposit limit.", metadata={"source": "Model-Tenancy-Act_2021.pdf"})
        mock_db.similarity_search_with_score.return_value = [(doc_mock, 0.80)]
        app.state.db = mock_db

        # Case 1: Retry removes hallucinated Section 80 -> returns clean retry text
        with patch("backend.invoke_gemini", side_effect=[
            "You can sue under Section 80 immediately.",
            "Under the Model Tenancy Act in the verified context, request your deposit refund in writing.",
        ]) as mock_llm:
            r1 = self.client.post("/chat", json={"message": "My landlord withheld my security deposit"})
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(mock_llm.call_count, 2)
            self.assertNotIn("Section 80", r1.json()["reply"])

        # Case 2: Retry STILL cites hallucinated Section 99 -> caps at 1 retry (total 2 calls) and falls back cleanly
        with patch("backend.invoke_gemini", side_effect=[
            "Section 99 gives double refund.",
            "Section 99 still applies here.",
        ]) as mock_llm2:
            r2 = self.client.post("/chat", json={"message": "My landlord withheld my security deposit"})
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(mock_llm2.call_count, 2)
            self.assertNotIn("Section 99", r2.json()["reply"])
            self.assertIn("indiacode.nic.in", r2.json()["reply"])
            self.assertIn("15100", r2.json()["reply"])

    def test_detect_required_script(self):
        """Deterministic Unicode script lock detects Gujarati, Marathi, Hindi, Telugu, Pure English, and Hinglish."""
        self.assertIn("Gujarati", backend.detect_required_script("મારા મકાનમાલિકે ડિપોઝિટ પાછી નથી આપી"))
        self.assertIn("Marathi", backend.detect_required_script("माझ्या घरमालकाने माझे पैसे परत केले नाहीत, काय करू शकतो?"))
        self.assertIn("Hindi", backend.detect_required_script("मेरे मकान मालिक ने सुरक्षा जमा वापस नहीं की है"))
        self.assertIn("Telugu", backend.detect_required_script("నా ల్యాప్‌టాప్ దొంగిలించబడింది, పోలీసులకు ఫిర్యాదు ఎలా చేయాలి?"))
        self.assertIn("Tamil", backend.detect_required_script("என் வீட்டு உரிமையாளர் பணத்தை திருப்பித் தரவில்லை"))
        self.assertIn("Punjabi", backend.detect_required_script("ਮੇਰੇ ਮਕਾਨ ਮਾਲਕ ਨੇ ਪੈਸੇ ਵਾਪਸ ਨਹੀਂ ਕੀਤੇ"))
        self.assertIn("Hinglish", backend.detect_required_script("Mera landlord deposit wapas nahi kar raha, kya karu?"))
        self.assertIn("Pure English", backend.detect_required_script("My landlord refused to refund my security deposit."))

    def test_xml_tag_leak_sanitizer(self):
        """Post-processing removes accidental internal XML tags and parenthetical citations while preserving legal prose."""
        leaked = (
            "This is not in <legal_context> or `<uploaded_document>` or &lt;user_message&gt; "
            "details</legal_context>. See Section 63 (<legal_context>) and (Legal Context), "
            "plus (from <uploaded_document>) and `(Uploaded Document)`."
        )
        cleaned = backend.strip_internal_xml_tags(leaked)
        self.assertNotIn("<legal_context>", cleaned)
        self.assertNotIn("</legal_context>", cleaned)
        self.assertNotIn("<uploaded_document>", cleaned)
        self.assertNotIn("&lt;user_message&gt;", cleaned)
        self.assertNotIn("()", cleaned)
        self.assertNotIn("Legal Context", cleaned)
        self.assertNotIn("Uploaded Document", cleaned)
        self.assertIn("See Section 63 and, plus and.", cleaned)
        self.assertEqual(
            backend.strip_internal_xml_tags("Section 138 applies (<legal_context>)."),
            "Section 138 applies.",
        )
        self.assertEqual(
            backend.strip_internal_xml_tags("Section 138 applies (Legal Context)."),
            "Section 138 applies.",
        )
        self.assertEqual(
            backend.strip_internal_xml_tags("Act, 2013 ([Source: POSH_act.pdf]) applies."),
            "Act, 2013 applies.",
        )
        self.assertEqual(
            backend.strip_internal_xml_tags("Under Section 26 [Source: POSH_act.pdf], fine is ₹50,000 (`[Source: BNS2023.pdf]`)."),
            "Under Section 26, fine is ₹50,000.",
        )
        self.assertEqual(
            backend.strip_internal_xml_tags("See clause [1] and [note] (from [Source: IPC.pdf], [Source: BSA2023.pdf])."),
            "See clause [1] and [note].",
        )

        normal_legal = "In the Indian legal context, Section 63(4)(c) of BSA 2023 applies (see Schedule I)."
        self.assertEqual(backend.strip_internal_xml_tags(normal_legal), normal_legal)

        # End-to-end /chat strips leaked tags and (<legal_context>) / (Legal Context) citations from output
        mock_db = MagicMock()
        doc_mock = MagicMock(page_content="Section 63 BSA electronic record.", metadata={"source": "BSA2023.pdf"})
        mock_db.similarity_search_with_score.return_value = [(doc_mock, 0.7)]
        app.state.db = mock_db
        with patch(
            "backend.invoke_gemini",
            return_value="Based on <legal_context>Section 63</legal_context> (<legal_context>), screenshots are valid (Legal Context).",
        ):
            r = self.client.post("/chat", json={"message": "Are WhatsApp screenshots valid evidence?"})
            self.assertEqual(r.status_code, 200)
            reply = r.json()["reply"]
            self.assertNotIn("<legal_context>", reply)
            self.assertNotIn("</legal_context>", reply)
            self.assertNotIn("()", reply)
            self.assertNotIn("Legal Context", reply)
            self.assertIn("Based on Section 63, screenshots are valid.", reply)

    def test_chat_multi_doc_boundary_truncates_safely_without_422_or_db_error(self):
        """Multi-doc comma-joined names > 255 chars and text > MAX_DOC_CONTEXT_CHARS truncate cleanly without 422."""
        long_doc_names = ", ".join(f"Legal_Annexure_Document_{i:02d}_Signed_Final.pdf" for i in range(12))
        self.assertGreater(len(long_doc_names), 255)
        combined_doc_text = ("Clause 1: Payment of Rs 50,000. " * 1500)  # > 45,000 chars
        self.assertGreater(len(combined_doc_text), backend.MAX_DOC_CONTEXT_CHARS)

        mock_db = MagicMock()
        mock_db.similarity_search_with_score.return_value = []
        app.state.db = mock_db

        # 1. Guest mode does not raise 422
        captured_prompts = []
        with patch("backend.invoke_gemini", side_effect=lambda p: (captured_prompts.append(p), "Multi-doc summary")[1]):
            resp_guest = self.client.post("/chat", json={
                "message": "Summarize all uploaded agreements",
                "document_name": long_doc_names,
                "document_text": combined_doc_text,
            })
            self.assertEqual(resp_guest.status_code, 200)
            doc_section = captured_prompts[0].split("<uploaded_document>\n")[1].split("\n</uploaded_document>")[0]
            self.assertEqual(len(doc_section), backend.MAX_DOC_CONTEXT_CHARS)

        # 2. Authenticated mode truncates document_name <= 255 and document_text <= MAX_DOC_CONTEXT_CHARS before DB insert
        mock_user = MagicMock()
        mock_user.id = "00000000-0000-0000-0000-000000000001"
        mock_user.email = "multidoc@example.com"
        app.dependency_overrides[backend.get_current_user] = lambda: mock_user
        inserted_session_payloads = []
        try:
            def table_dispatch(table_name):
                t_mock = MagicMock()
                if table_name == "sessions":
                    def mock_insert(payload):
                        inserted_session_payloads.append(payload)
                        ins = MagicMock()
                        ins.execute.return_value.data = [{"id": "00000000-0000-0000-0000-000000000077"}]
                        return ins
                    t_mock.insert.side_effect = mock_insert
                elif table_name == "messages":
                    t_mock.insert.return_value.execute.return_value.data = [{"id": 1}]
                return t_mock

            with patch("backend.supabase.table", side_effect=table_dispatch), \
                 patch("backend.get_history_for_prompt", return_value="No previous conversation."), \
                 patch("backend.invoke_gemini", return_value="Authenticated multi-doc reply"):
                resp_auth = self.client.post(
                    "/chat",
                    headers={"Authorization": "Bearer valid-token"},
                    json={
                        "message": "Review these files",
                        "document_name": long_doc_names,
                        "document_text": combined_doc_text,
                    },
                )
                self.assertEqual(resp_auth.status_code, 200)
                self.assertEqual(len(inserted_session_payloads), 1)
                saved = inserted_session_payloads[0]
                self.assertLessEqual(len(saved["document_name"]), 255)
                self.assertEqual(len(saved["document_text"]), backend.MAX_DOC_CONTEXT_CHARS)
        finally:
            app.dependency_overrides.pop(backend.get_current_user, None)

    def test_rewrite_routes_to_secondary_flash_lite_first(self):
        """Query rewrite prioritizes secondary flash-lite model to preserve primary model RPM."""
        with patch.object(
            backend,
            "GEMINI_MODELS",
            ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash"],
        ):
            ordered = backend._get_rewrite_models()
            self.assertEqual(ordered[0], "gemini-3.1-flash-lite")
            self.assertEqual(ordered[-1], "gemini-3.5-flash-lite")

    def test_retrieval_recall_top8_on_real_jurixai_db(self):
        """Verify BSA WhatsApp, POSH ICC penalty, and MV drunk driving recall within rag_top_k=8."""
        import shutil
        import tempfile
        from langchain_chroma import Chroma
        from langchain_huggingface import HuggingFaceEmbeddings

        db_dir = backend.CHROMA_DIR
        self.assertTrue(os.path.exists(db_dir), f"Canonical Chroma DB missing at {db_dir}")

        local_model = os.path.join(backend.BASE_DIR, "local_model_cache", "all-MiniLM-L6-v2")
        emb = HuggingFaceEmbeddings(model_name=local_model if os.path.exists(local_model) else "all-MiniLM-L6-v2")

        # Copy DB to a temp directory so SQLite RW opens during tests never dirty git working tree
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            tmp_db_path = os.path.join(tmp_dir, "Jurixai_db")
            shutil.copytree(db_dir, tmp_db_path)
            vs = Chroma(persist_directory=tmp_db_path, embedding_function=emb)

            # 1. BSA Section 63 + Schedule certificate (HASH value / PART A) for WhatsApp/electronic record
            ctx_bsa, hits_bsa, _, src_bsa, _ = backend.retrieve_relevant_context(
                vs,
                "Are WhatsApp chat screenshots and call recordings admissible in an Indian court under the Bharatiya Sakshya Adhiniyam (BSA), 2023? What certificate is required?",
            )
            self.assertGreater(hits_bsa, 0)
            self.assertLessEqual(hits_bsa, backend.RAG_TOP_K)
            self.assertIn("[Source: BSA2023.pdf]", ctx_bsa)
            self.assertIn("BSA2023.pdf", src_bsa)
            self.assertIn("63", ctx_bsa)
            self.assertTrue("HASH" in ctx_bsa or "PART A" in ctx_bsa, "Expected BSA certificate Schedule chunk in top-8")

            # 2. POSH ICC penalty (three months + fifty thousand rupees from POSH_act.pdf)
            ctx_posh, hits_posh, _, src_posh, _ = backend.retrieve_relevant_context(
                vs,
                "POSH Act: Limitation period for filing complaints and penalties for non-constitution of Internal Complaints Committee (ICC) in establishments with 25 employees.",
            )
            self.assertGreater(hits_posh, 0)
            self.assertLessEqual(hits_posh, backend.RAG_TOP_K)
            self.assertIn("[Source: POSH_act.pdf]", ctx_posh)
            self.assertIn("POSH_act.pdf", src_posh)
            self.assertIn("three months", ctx_posh.lower())
            self.assertIn("fifty thousand rupees", ctx_posh.lower())

            # 3. Motor Vehicles drunk driving (Section 185 / 206)
            ctx_mv, hits_mv, _, src_mv, _ = backend.retrieve_relevant_context(
                vs, "What is the punishment for drunk driving in India?"
            )
            self.assertGreater(hits_mv, 0)
            self.assertLessEqual(hits_mv, backend.RAG_TOP_K)
            self.assertIn("[Source: Motor Vehicles (Amendment) Act, 2019.pdf]", ctx_mv)
            self.assertIn("Motor Vehicles (Amendment) Act, 2019.pdf", src_mv)
            self.assertIn("185", ctx_mv)

            # 4. Multi-Act compound query (IPC 420 -> BNS 318 AND Zero FIR under BNSS 173)
            ctx_multi, hits_multi, _, src_multi, _ = backend.retrieve_relevant_context(
                vs, "What is the BNS equivalent of IPC 420 and how do I file a Zero FIR under BNSS?"
            )
            self.assertGreater(hits_multi, 0)
            self.assertLessEqual(hits_multi, backend.RAG_TOP_K)
            self.assertTrue(
                any(s in src_multi for s in ("BNS2023.pdf", "COMPARATIVE-TABLE-OF-IPC-1860-BNS-2023-ADV-GURENDER-RANA.pdf")),
                f"Expected BNS/IPC source in multi-Act retrieval, got {src_multi}",
            )
            self.assertTrue(
                any("Suraksha" in s or "CRPC" in s for s in src_multi),
                f"Expected BNSS/CrPC source in multi-Act retrieval, got {src_multi}",
            )
            self.assertIn("318", ctx_multi)
            self.assertIn("173", ctx_multi)

            # Non-legal & unindexed statutory domains drop all chunks cleanly (triggering Hard Abstention Gate)
            for out_of_scope_query in (
                "Chocolate cake recipe baking instructions",
                "My builder delayed RERA project possession by 2 years; can I get full refund and interest?",
                "Can I claim Section 54 capital gains exemption on selling my flat under the Income Tax Act?",
                "What are patent infringement remedies under Patents Act 1970 India?",
            ):
                _, hits_oos, _, _, _ = backend.retrieve_relevant_context(vs, out_of_scope_query)
                self.assertEqual(hits_oos, 0, f"Expected hard abstention (0 hits) for: {out_of_scope_query}")

            vs._client._system.stop()
            vs._client = None

        # Gujarati numerals (૧૮૫ -> 185) validate against ASCII allowed_context while fake Gujarati numerals fail
        self.assertEqual(
            backend.find_ungrounded_citations("મોટર વ્હીકલ એક્ટની કલમ ૧૮૫ લાગુ પડે છે.", "Section 185 Motor Vehicles Act"),
            [],
        )
        self.assertEqual(
            backend.find_ungrounded_citations("મોટર વ્હીકલ એક્ટની કલમ ૯૯૯ લાગુ પડે છે.", "Section 185 Motor Vehicles Act"),
            ["કલમ ૯૯૯"],
        )
        self.assertIn("indiacode.nic.in", backend._deterministic_abstention_fallback("દારૂ પીને ગાડી ચલાવવી"))
        self.assertIn("માફ કરશો", backend._deterministic_abstention_fallback("દારૂ પીને ગાડી ચલાવવી"))

    def test_source_chunk_labeling_and_toc_downranking(self):
        """Retrieved chunks carry [Source: filename] headers and TOC/index pages rank below substantive sections."""
        toc_doc_1 = MagicMock(
            page_content="ARRANGEMENT OF SECTIONS CHAPTER VI 26. Penalty for non-compliance.",
            metadata={"source": "POSH_act.pdf"},
        )
        toc_doc_2 = MagicMock(
            page_content="HomePage Corresponding Section Table of BSA 61. Electronic record. 62. Special provisions. 63. Admissibility.",
            metadata={"source": "BSA2023.pdf"},
        )
        toc_doc_3 = MagicMock(
            page_content="26. Penalty........ 50",
            metadata={"source": "POSH_act.pdf"},
        )
        body_doc = MagicMock(
            page_content="Whoever contravenes provisions of section 4 shall be punishable with fine which may extend to fifty thousand rupees.",
            metadata={"source": "POSH_act.pdf"},
        )
        other_act_doc = MagicMock(
            page_content="Employer failing to comply with this Code shall be punishable with fine which may extend to ten thousand rupees.",
            metadata={"source": "payment of wages.pdf"},
        )

        self.assertGreater(backend._toc_chunk_penalty(toc_doc_1.page_content), 0.0)
        self.assertGreater(backend._toc_chunk_penalty(toc_doc_2.page_content), 0.0)
        self.assertGreater(backend._toc_chunk_penalty(toc_doc_3.page_content), 0.0)
        self.assertEqual(backend._toc_chunk_penalty(body_doc.page_content), 0.0)

        mock_db = MagicMock()
        # Even though TOC docs have slightly better raw L2 (0.60 vs 0.68), body_doc ranks FIRST
        mock_db.similarity_search_with_score.return_value = [
            (toc_doc_1, 0.60),
            (toc_doc_3, 0.61),
            (other_act_doc, 0.65),
            (body_doc, 0.68),
        ]
        ctx, hits, _, srcs, _ = backend.retrieve_relevant_context(
            mock_db, "What is the penalty under POSH if ICC is not formed?", k=4
        )
        self.assertEqual(hits, 4)
        self.assertTrue(ctx.startswith("[Source: POSH_act.pdf]\nWhoever contravenes"))
        self.assertIn("[Source: payment of wages.pdf]\nEmployer failing", ctx)
        self.assertEqual(srcs[0], "POSH_act.pdf")
        self.assertLess(ctx.index("Whoever contravenes"), ctx.index("ARRANGEMENT OF SECTIONS"))

        # Verify closed-book /chat prompt preserves [Source: ...] header and cross-Act attribution rules
        captured_prompts = []
        app.state.db = mock_db
        with patch("backend.invoke_gemini", side_effect=lambda p: (captured_prompts.append(p), "POSH Act carries a ₹50,000 fine.")[1]):
            resp = self.client.post("/chat", json={"message": "What is the penalty if a company has no ICC under POSH?"})
            self.assertEqual(resp.status_code, 200)
            self.assertIn("[Source: POSH_act.pdf]", captured_prompts[0])
            self.assertIn("SOURCE ATTRIBUTION GUARD", captured_prompts[0])
            self.assertIn("CROSS-ACT ISOLATION", captured_prompts[0])

if __name__ == "__main__":
    unittest.main()

