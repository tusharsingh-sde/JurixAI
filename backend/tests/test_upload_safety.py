import asyncio
import io
import os
import sys
import tempfile
from typing import Optional
import unittest
from unittest.mock import MagicMock, patch
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from PIL import Image
import pytesseract
import pypdfium2

sys.path.insert(0, os.path.abspath("backend"))
import backend
from backend import app, get_current_user


def _build_digital_pdf(pages_text: list[str]) -> bytes:
    """Create a valid multi-page digital PDF with selectable Helvetica text for testing."""
    objects: list[tuple[int, bytes]] = []
    page_refs: list[tuple[int, int]] = []
    next_id = 4

    for txt in pages_text:
        pid = next_id
        cid = next_id + 1
        next_id += 2
        page_refs.append((pid, cid))
        escaped = txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        # Break long text into 90-char lines so PDFium parses cleanly
        lines = [escaped[i : i + 90] for i in range(0, len(escaped), 90)] or [""]
        ops = ["BT /F1 10 Tf 40 760 Td"]
        for idx, line in enumerate(lines[:55]):
            if idx > 0:
                ops.append("0 -12 Td")
            ops.append(f"({line}) Tj")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1", errors="replace")
        objects.append(
            (
                pid,
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>".encode("ascii"),
            )
        )
        objects.append(
            (
                cid,
                f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
                + stream
                + b"\nendstream",
            )
        )

    kids = " ".join(f"{pid} 0 R" for pid, _ in page_refs)
    objects.append((1, b"<< /Type /Catalog /Pages 2 0 R >>"))
    objects.append((2, f"<< /Type /Pages /Kids [{kids}] /Count {len(page_refs)} >>".encode("ascii")))
    objects.append((3, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"))
    objects.sort(key=lambda item: item[0])

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj_id, body in objects:
        offsets.append(len(out))
        out.extend(f"{obj_id} 0 obj\n".encode("ascii") + body + b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


def _build_scanned_pdf(num_pages: int) -> bytes:
    """Create a blank multi-page PDF without selectable text."""
    pdf_doc = pypdfium2.PdfDocument.new()
    try:
        for _ in range(num_pages):
            pdf_doc.new_page(width=200, height=200)
        buf = io.BytesIO()
        pdf_doc.save(buf)
        return buf.getvalue()
    finally:
        pdf_doc.close()


class TestUploadSafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mock_user = MagicMock()
        cls.mock_user.id = "00000000-0000-0000-0000-000000000001"
        cls.mock_user.email = "test@example.com"
        app.dependency_overrides[get_current_user] = lambda: cls.mock_user
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        app.dependency_overrides.clear()

    def setUp(self):
        backend.limiter.reset()
        backend._user_rate_buckets.clear()
        backend.reset_global_daily_counter()
        backend.reset_dead_models()
        backend.reset_unsupported_thinking_models()

    def test_default_upload_and_ocr_limits(self):
        """Default limits match production 30 MB / 30k chars / 10 OCR pages specifications."""
        self.assertEqual(backend.MAX_UPLOAD_MB, 30)
        self.assertEqual(backend.MAX_DOC_CONTEXT_CHARS, 30000)
        self.assertEqual(backend.MAX_OCR_PAGES, 10)
        self.assertEqual(backend.MAX_IMAGE_DIMENSION, 2048)

    def test_oversized_file_content_length_returns_413(self):
        """Content-Length exceeding 30 MB must immediately return 413 without loading body."""
        resp = self.client.post(
            "/upload",
            files={"file": ("large.pdf", b"small bytes", "application/pdf")},
            headers={"Content-Length": str(31 * 1024 * 1024)},
        )
        self.assertEqual(resp.status_code, 413)
        self.assertEqual(resp.json()["detail"], "File exceeds the 30 MB single-file limit.")

    def test_streaming_chunked_upload_over_30mb_returns_413_and_cleans_temp_file(self):
        """Streaming upload > 30 MB in 1 MB chunks aborts with 413 and deletes its temp file."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            real_named_temp = tempfile.NamedTemporaryFile

            def tracked_temp(*args, **kwargs):
                kwargs["dir"] = tmp_dir
                return real_named_temp(*args, **kwargs)

            chunks = [b"%PDF-1.4\n" + (b"A" * (1024 * 1024 - 9))] + [
                b"B" * (1024 * 1024) for _ in range(30)
            ] + [b""]
            chunk_iter = iter(chunks)

            fake_upload = MagicMock()
            fake_upload.filename = "huge_bundle.pdf"
            fake_upload.content_type = "application/pdf"

            async def fake_read(size=-1):
                return next(chunk_iter, b"")

            async def fake_close():
                return None

            fake_upload.read = fake_read
            fake_upload.close = fake_close

            real_request = Request(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/upload",
                    "headers": [],
                    "query_string": b"",
                    "app": app,
                    "client": ("127.0.0.1", 12345),
                }
            )

            with patch("backend.tempfile.NamedTemporaryFile", side_effect=tracked_temp), \
                 patch("backend.extract_document_text_sync") as mock_extract:
                with self.assertRaises(HTTPException) as ctx:
                    asyncio.run(
                        backend.process_document(
                            request=real_request,
                            file=fake_upload,
                            user=self.mock_user,
                        )
                    )
                self.assertEqual(ctx.exception.status_code, 413)
                self.assertEqual(ctx.exception.detail, "File exceeds the 30 MB single-file limit.")
                mock_extract.assert_not_called()

            self.assertEqual(os.listdir(tmp_dir), [], "Temporary file must be deleted on 413 abort")

    def test_unsupported_extension_mime_and_empty_file_return_400(self):
        """Unsupported extension, mismatched MIME, or 0-byte files return clean HTTP 400."""
        resp_ext = self.client.post(
            "/upload",
            files={"file": ("notes.docx", b"PK\x03\x04fake", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )
        self.assertEqual(resp_ext.status_code, 400)

        resp_mime = self.client.post(
            "/upload",
            files={"file": ("notice.pdf", b"%PDF-1.4 sample", "text/plain")},
        )
        self.assertEqual(resp_mime.status_code, 400)

        resp_empty = self.client.post(
            "/upload",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        self.assertEqual(resp_empty.status_code, 400)

    def test_fake_pdf_missing_header_and_corrupt_pdf_return_400(self):
        """Missing %PDF header or corrupt PDF returns clean 400 (never 500) and cleans temp files."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            real_named_temp = tempfile.NamedTemporaryFile

            def tracked_temp(*args, **kwargs):
                kwargs["dir"] = tmp_dir
                return real_named_temp(*args, **kwargs)

            with patch("backend.tempfile.NamedTemporaryFile", side_effect=tracked_temp):
                resp_fake = self.client.post(
                    "/upload",
                    files={"file": ("spoofed.pdf", b"This is plain text pretending to be a PDF.", "application/pdf")},
                )
                self.assertEqual(resp_fake.status_code, 400)
                self.assertIn("%pdf header", resp_fake.json()["detail"].lower())

                resp_corrupt = self.client.post(
                    "/upload",
                    files={"file": ("corrupt.pdf", b"%PDF-1.4\nnot-actually-valid-xref-or-objects", "application/pdf")},
                )
                self.assertEqual(resp_corrupt.status_code, 400)
                self.assertIn("corrupt pdf", resp_corrupt.json()["detail"].lower())

            self.assertEqual(os.listdir(tmp_dir), [], "Temporary files must be cleaned up on 400 errors")

    def test_spoofed_image_format_and_webp_validation(self):
        """Spoofed GIF/bad WebP return 400; valid WebP is accepted and routed to Vision OCR."""
        gif_bytes = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\xff\xff\xff\x00\x00\x00!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
        resp_gif = self.client.post(
            "/upload",
            files={"file": ("spoofed.png", gif_bytes, "image/png")},
        )
        self.assertEqual(resp_gif.status_code, 400)
        self.assertIn("jpg, jpeg, png, and webp", resp_gif.json()["detail"].lower())

        resp_bad_webp = self.client.post(
            "/upload",
            files={"file": ("bad.webp", b"RIFF\x00\x00\x00\x00XXXXcorrupt", "image/webp")},
        )
        self.assertEqual(resp_bad_webp.status_code, 400)

        buf = io.BytesIO()
        Image.new("RGB", (120, 80), "white").save(buf, format="WEBP")
        webp_bytes = buf.getvalue()

        with patch("backend.run_gemini_vision_ocr", return_value="क्रेता एवं विक्रेता समझौता ₹50,000") as mock_vision, \
             patch("backend.run_tesseract_ocr") as mock_tess:
            resp_webp = self.client.post(
                "/upload",
                files={"file": ("agreement.webp", webp_bytes, "image/webp")},
            )
            self.assertEqual(resp_webp.status_code, 200)
            self.assertIn("₹50,000", resp_webp.json()["extracted_text"])
            mock_vision.assert_called_once()
            mock_tess.assert_not_called()

    def test_decompression_bomb_returns_400(self):
        """Images triggering DecompressionBombError return 400, never 500."""
        with patch("PIL.Image.open") as mock_open:
            mock_open.side_effect = Image.DecompressionBombError("Image exceeds limits")
            resp = self.client.post(
                "/upload",
                files={"file": ("bomb.png", b"\x89PNG\r\n\x1a\nfakeimagebytes", "image/png")},
            )
            self.assertEqual(resp.status_code, 400)
            self.assertIn("decompression bomb", resp.json()["detail"].lower())

    def test_digital_pdf_skips_vision_and_early_exits_at_max_doc_context_chars(self):
        """Digital PDF uses local text extraction (0 OCR calls) and stops early at MAX_DOC_CONTEXT_CHARS."""
        # 10 pages x ~4,500 chars each = ~45,000 chars total (exceeds 30,000 cap around page 7)
        pages = [
            f"Page {i + 1} Contract Clause Section {100 + i}: " + ("Legal text clause. " * 220)
            for i in range(10)
        ]
        pdf_bytes = _build_digital_pdf(pages)

        with patch("backend.run_gemini_vision_ocr") as mock_vision, \
             patch("backend.run_tesseract_ocr") as mock_tess, \
             self.assertLogs("jurixai", level="INFO") as log_ctx:
            resp = self.client.post(
                "/upload",
                files={"file": ("contract_digital.pdf", pdf_bytes, "application/pdf")},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertTrue(data["truncated"])
            self.assertLessEqual(len(data["extracted_text"]), backend.MAX_DOC_CONTEXT_CHARS)
            self.assertIn("Page 1 Contract Clause", data["extracted_text"])
            # Early exit must not reach Page 10
            self.assertNotIn("Page 10 Contract Clause", data["extracted_text"])
            mock_vision.assert_not_called()
            mock_tess.assert_not_called()

        joined_logs = "\n".join(log_ctx.output)
        self.assertIn("ocr_engine=digital", joined_logs)
        self.assertIn("truncated=True", joined_logs)

    def test_oversized_image_downscaled_to_2048_and_routed_to_gemini_vision(self):
        """Oversized RGBA PNG is downscaled <= 2048px RGB JPEG before Gemini Vision OCR."""
        img = Image.new("RGBA", (3200, 1600), (255, 255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        captured_messages = []

        def fake_invoke(messages, **kwargs):
            captured_messages.append((messages, kwargs))
            return "తెలుగు మరియు English Notice ₹1,25,000 [illegible]"

        with patch("backend.invoke_gemini", side_effect=fake_invoke), \
             patch("backend.run_tesseract_ocr") as mock_tess:
            resp = self.client.post(
                "/upload",
                files={"file": ("notice_scan.png", png_bytes, "image/png")},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertIn("తెలుగు", data["extracted_text"])
            self.assertIn("[illegible]", data["extracted_text"])
            mock_tess.assert_not_called()

        self.assertEqual(len(captured_messages), 1)
        messages, kwargs = captured_messages[0]
        self.assertEqual(kwargs.get("models"), backend.GEMINI_MODELS)
        parts = messages[0].content
        self.assertIn("Extract all readable text", parts[0]["text"])
        data_url = parts[1]["image_url"]["url"]
        self.assertTrue(data_url.startswith("data:image/jpeg;base64,"))
        import base64
        decoded = base64.b64decode(data_url.split(",", 1)[1])
        with Image.open(io.BytesIO(decoded)) as sent_img:
            self.assertEqual(sent_img.format, "JPEG")
            self.assertEqual(sent_img.mode, "RGB")
            self.assertLessEqual(max(sent_img.size), 2048)

    def test_gemini_vision_falls_back_cleanly_to_tesseract_on_failure(self):
        """When Gemini Vision fails with 429/503/504 across all models, Tesseract fallback succeeds."""
        pdf_bytes = _build_scanned_pdf(2)

        with patch("backend.get_gemini_model") as mock_get_model, \
             patch("backend.run_tesseract_ocr", return_value="FIRST INFORMATION REPORT UNDER SECTION 154 CRPC") as mock_tess:
            mock_model = MagicMock()
            mock_model.invoke.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
            mock_get_model.return_value = mock_model

            resp = self.client.post(
                "/upload",
                files={"file": ("fir_scan.pdf", pdf_bytes, "application/pdf")},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertIn("SECTION 154 CRPC", data["extracted_text"])
            self.assertFalse(data["truncated"])
            # Transient Vision outage on page 1 short-circuits Vision on page 2 -> both pages use Tesseract
            self.assertEqual(mock_tess.call_count, 2)

    def test_gemini_vision_handles_gemini3_content_block_list_response(self):
        """Gemini 3.x list-of-blocks AIMessage.content (including thinking blocks) extracts text without fallback."""
        img_buf = io.BytesIO()
        Image.new("RGB", (200, 100), "white").save(img_buf, format="PNG")

        mock_model = MagicMock()
        mock_model.invoke.return_value = MagicMock(
            content=[
                {"type": "thinking", "thinking": "Internal reasoning"},
                {"type": "text", "text": "Legal Notice Section 138 ₹25,000"},
            ]
        )

        with patch("backend.get_gemini_model", return_value=mock_model), \
             patch("backend.run_tesseract_ocr") as mock_tess, \
             self.assertLogs("jurixai", level="INFO") as log_ctx:
            resp = self.client.post(
                "/upload",
                files={"file": ("notice_g3.png", img_buf.getvalue(), "image/png")},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["extracted_text"], "Legal Notice Section 138 ₹25,000")
            mock_tess.assert_not_called()

        self.assertIn("ocr_engine=gemini_vision", "\n".join(log_ctx.output))

    def test_vision_retries_next_model_when_first_returns_empty_and_logs_metadata(self):
        """When Vision model #1 returns empty text (e.g. RECITATION / thinking-only), fallback tries model #2 before Tesseract."""
        img_buf = io.BytesIO()
        Image.new("RGB", (240, 120), "white").save(img_buf, format="PNG")

        empty_model = MagicMock()
        empty_model.invoke.return_value = MagicMock(
            content=[{"type": "thinking", "thinking": "Internal reasoning"}],
            response_metadata={"finish_reason": "RECITATION", "safety_ratings": []},
        )
        ok_model = MagicMock()
        ok_model.invoke.return_value = MagicMock(
            content=[{"type": "text", "text": "GOVERNMENT CERTIFICATE No. 402/2026"}],
            response_metadata={"finish_reason": "STOP"},
        )

        def fake_get_model(model_name, **kwargs):
            if model_name == "model-empty":
                return empty_model
            return ok_model

        with patch.object(backend, "GEMINI_MODELS", ["model-empty", "model-ok"]), \
             patch("backend.get_gemini_model", side_effect=fake_get_model), \
             patch("backend.run_tesseract_ocr") as mock_tess, \
             self.assertLogs("jurixai", level="INFO") as log_ctx:
            resp = self.client.post(
                "/upload",
                files={"file": ("certificate.png", img_buf.getvalue(), "image/png")},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["extracted_text"], "GOVERNMENT CERTIFICATE No. 402/2026")
            mock_tess.assert_not_called()

        joined_logs = "\n".join(log_ctx.output)
        self.assertIn("model-empty", joined_logs)
        self.assertIn("RECITATION", joined_logs)
        self.assertIn("content_blocks=", joined_logs)
        self.assertIn("ocr_engine=gemini_vision", joined_logs)

    def test_vision_recitation_retries_same_model_with_structured_prompt_before_fallback(self):
        """When primary Vision model hits RECITATION, run_gemini_vision_ocr retries once on same model with _OCR_VISION_STRUCTURED_PROMPT."""
        img_buf = io.BytesIO()
        Image.new("RGB", (240, 120), "white").save(img_buf, format="PNG")

        seen_prompts: list[str] = []
        primary_model = MagicMock()
        secondary_model = MagicMock()

        def primary_invoke(messages):
            prompt_text = messages[0].content[0]["text"]
            seen_prompts.append(prompt_text)
            if len(seen_prompts) == 1:
                return MagicMock(
                    content=[],
                    response_metadata={"finish_reason": "RECITATION"},
                )
            return MagicMock(
                content=[{"type": "text", "text": "Document Type: Marriage Certificate\nDate: 12-05-2024"}],
                response_metadata={"finish_reason": "STOP"},
            )

        primary_model.invoke.side_effect = primary_invoke

        def fake_get_model(model_name, **kwargs):
            if model_name == "gemini-3.1-flash-lite":
                return primary_model
            return secondary_model

        with patch.object(backend, "GEMINI_MODELS", ["gemini-3.1-flash-lite", "gemini-3.8-flash"]), \
             patch("backend.get_gemini_model", side_effect=fake_get_model), \
             patch("backend.run_tesseract_ocr") as mock_tess, \
             self.assertLogs("jurixai", level="INFO") as log_ctx:
            resp = self.client.post(
                "/upload",
                files={"file": ("official_certificate.png", img_buf.getvalue(), "image/png")},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn("Document Type: Marriage Certificate", resp.json()["extracted_text"])

        # Same primary model retried once with structured prompt; slower model & Tesseract never touched
        self.assertEqual(primary_model.invoke.call_count, 2)
        secondary_model.invoke.assert_not_called()
        mock_tess.assert_not_called()
        self.assertEqual(seen_prompts[0], backend._OCR_VISION_PROMPT)
        self.assertEqual(seen_prompts[1], backend._OCR_VISION_STRUCTURED_PROMPT)
        joined_logs = "\n".join(log_ctx.output)
        self.assertIn("ocr_mode=structured_fallback", joined_logs)
        self.assertIn("ocr_engine=gemini_vision", joined_logs)

    def test_unsupported_thinking_level_model_cached_and_non_flash_lite_skipped(self):
        """Models rejecting thinking_level are cached in _unsupported_thinking_models; non-flash-lite models skip thinking_level."""
        # 1. Non-flash-lite models do not receive thinking_level='minimal'
        non_lite_model = backend.get_gemini_model("gemini-3.8-flash", thinking_level="minimal")
        self.assertIsNone(non_lite_model.reasoning_effort)
        hydrogen_model = backend.get_gemini_model("gemini-4-hydrogen", thinking_level="minimal")
        self.assertIsNone(hydrogen_model.reasoning_effort)

        # 2. A flash-lite model rejecting thinking_level caches into _unsupported_thinking_models
        thinking_calls: list[Optional[str]] = []

        def fake_get_model(model_name, **kwargs):
            tl = kwargs.get("thinking_level")
            effective_tl = tl if backend._supports_thinking_level(model_name) else None
            thinking_calls.append(effective_tl)
            mock_m = MagicMock()
            if effective_tl is not None:
                mock_m.invoke.side_effect = RuntimeError("400 INVALID_ARGUMENT: thinking_level is not supported")
            else:
                mock_m.invoke.return_value = MagicMock(
                    content=[{"type": "text", "text": "Extracted text after fallback"}],
                    response_metadata={"finish_reason": "STOP"},
                )
            return mock_m

        with patch.object(backend, "GEMINI_MODELS", ["gemini-3.5-flash-lite"]), \
             patch("backend.get_gemini_model", side_effect=fake_get_model):
            first = backend.run_gemini_vision_ocr(b"\xff\xd8\xff\xe0fakejpeg")
            self.assertEqual(first, "Extracted text after fallback")
            self.assertIn("gemini-3.5-flash-lite", backend._unsupported_thinking_models)
            self.assertEqual(thinking_calls, ["minimal", None])

            # Subsequent call skips thinking_level entirely (no wasted 400 round-trip)
            second = backend.run_gemini_vision_ocr(b"\xff\xd8\xff\xe0fakejpeg")
            self.assertEqual(second, "Extracted text after fallback")
            self.assertEqual(thinking_calls, ["minimal", None, None])

    def test_valid_image_returns_503_when_vision_fails_or_empty_and_tesseract_missing(self):
        """Valid image whose Vision OCR fails/returns empty AND Tesseract is missing returns 503, never 400."""
        img_buf = io.BytesIO()
        Image.new("RGB", (200, 120), "white").save(img_buf, format="PNG")
        png_bytes = img_buf.getvalue()

        with patch("backend.run_gemini_vision_ocr", return_value=""), \
             patch("backend.pytesseract.image_to_string", side_effect=pytesseract.TesseractNotFoundError()):
            resp_empty_vision = self.client.post(
                "/upload",
                files={"file": ("valid_cert.png", png_bytes, "image/png")},
            )
            self.assertEqual(resp_empty_vision.status_code, 503)
            self.assertEqual(
                resp_empty_vision.json()["detail"],
                "Document OCR service is temporarily unavailable. Please try again shortly.",
            )

        with patch("backend.run_gemini_vision_ocr", side_effect=backend.GeminiUpstreamUnavailableError("429")), \
             patch("backend.pytesseract.image_to_string", side_effect=pytesseract.TesseractNotFoundError()):
            resp_err_vision = self.client.post(
                "/upload",
                files={"file": ("valid_cert2.png", png_bytes, "image/png")},
            )
            self.assertEqual(resp_err_vision.status_code, 503)
            self.assertEqual(
                resp_err_vision.json()["detail"],
                "Document OCR service is temporarily unavailable. Please try again shortly.",
            )

    def test_valid_blank_image_returns_422_when_ocr_cleanly_detects_no_text(self):
        """Valid blank image returns 422 when OCR runs cleanly without errors and finds no text."""
        img_buf = io.BytesIO()
        Image.new("RGB", (200, 120), "white").save(img_buf, format="PNG")

        with patch("backend.run_gemini_vision_ocr", return_value=""), \
             patch("backend.run_tesseract_ocr", return_value=""):
            resp = self.client.post(
                "/upload",
                files={"file": ("blank_photo.png", img_buf.getvalue(), "image/png")},
            )
            self.assertEqual(resp.status_code, 422)
            self.assertEqual(resp.json()["detail"], "No readable text was detected in this image.")

    def test_configure_tesseract_cmd_checks_env_and_windows_paths(self):
        """_configure_tesseract_cmd supports TESSERACT_CMD and Windows LocalAppData/Program Files fallbacks."""
        orig_cmd = pytesseract.pytesseract.tesseract_cmd
        try:
            with patch.dict(os.environ, {"TESSERACT_CMD": r"C:\Custom\tesseract.exe"}, clear=False), \
                 patch("backend.os.path.exists", side_effect=lambda p: p == r"C:\Custom\tesseract.exe"), \
                 patch("backend.shutil.which", return_value=None):
                resolved = backend._configure_tesseract_cmd(force=True)
                self.assertEqual(resolved, r"C:\Custom\tesseract.exe")
                self.assertEqual(pytesseract.pytesseract.tesseract_cmd, r"C:\Custom\tesseract.exe")

            expected_local = os.path.join(r"C:\Users\tester\AppData\Local", "Programs", "Tesseract-OCR", "tesseract.exe")
            with patch.dict(os.environ, {"TESSERACT_CMD": "", "TESSERACT_PATH": "", "LOCALAPPDATA": r"C:\Users\tester\AppData\Local"}, clear=False), \
                 patch("backend.os.name", "nt"), \
                 patch("backend.shutil.which", return_value=None), \
                 patch("backend.os.path.exists", side_effect=lambda p: p == expected_local):
                resolved_win = backend._configure_tesseract_cmd(force=True)
                self.assertEqual(resolved_win, expected_local)
                self.assertEqual(pytesseract.pytesseract.tesseract_cmd, expected_local)
        finally:
            pytesseract.pytesseract.tesseract_cmd = orig_cmd

    def test_scanned_pdf_ocr_fallback_returns_422_when_empty(self):
        """Scanned PDF with no embedded text and empty Vision + Tesseract output returns 422."""
        pdf_bytes = _build_scanned_pdf(1)

        with patch("backend.run_gemini_vision_ocr", return_value=""), \
             patch("backend.run_tesseract_ocr", return_value=""):
            resp = self.client.post(
                "/upload",
                files={"file": ("scanned_blank.pdf", pdf_bytes, "application/pdf")},
            )
            self.assertEqual(resp.status_code, 422)

    def test_scanned_pdf_ocr_fallback_succeeds(self):
        """Scanned PDF extracts text via Tesseract fallback when Vision fails."""
        pdf_bytes = _build_scanned_pdf(1)

        with patch("backend.run_gemini_vision_ocr", side_effect=backend.GeminiUpstreamUnavailableError("503")), \
             patch("backend.run_tesseract_ocr", return_value="FIRST INFORMATION REPORT UNDER SECTION 154 CRPC"):
            resp = self.client.post(
                "/upload",
                files={"file": ("fir_scan.pdf", pdf_bytes, "application/pdf")},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertIn("SECTION 154 CRPC", data["extracted_text"])
            self.assertFalse(data["truncated"])

    def test_max_ocr_pages_cap_on_multipage_scanned_pdf(self):
        """Multi-page scanned PDF stops cleanly at MAX_OCR_PAGES and marks truncated=True."""
        pdf_bytes = _build_scanned_pdf(13)

        with patch("backend.MAX_OCR_PAGES", 10), \
             patch("backend.run_gemini_vision_ocr", return_value="Scanned page text") as mock_vision, \
             patch("backend.run_tesseract_ocr") as mock_tess, \
             self.assertLogs("jurixai", level="INFO") as log_ctx:
            resp = self.client.post(
                "/upload",
                files={"file": ("long_scan.pdf", pdf_bytes, "application/pdf")},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertTrue(data["truncated"])
            self.assertEqual(mock_vision.call_count, 10)
            mock_tess.assert_not_called()

        joined_logs = "\n".join(log_ctx.output)
        self.assertIn("pages_processed=10", joined_logs)
        self.assertIn("ocr_pages=10", joined_logs)
        self.assertIn("ocr_engine=gemini_vision", joined_logs)
        self.assertIn("truncated=True", joined_logs)

    def test_mixed_pdf_only_ocrs_scanned_pages_and_logs_mixed_engine(self):
        """Mixed PDF uses local text for digital pages and OCR only for scanned pages."""
        digital_pdf = pypdfium2.PdfDocument(_build_digital_pdf([
            "Digital page with enough selectable text exceeding forty non-whitespace characters easily."
        ]))
        blank_pdf = pypdfium2.PdfDocument(_build_scanned_pdf(1))
        mixed_doc = pypdfium2.PdfDocument.new()
        try:
            mixed_doc.import_pages(digital_pdf)
            mixed_doc.import_pages(blank_pdf)
            buf = io.BytesIO()
            mixed_doc.save(buf)
            mixed_bytes = buf.getvalue()
        finally:
            mixed_doc.close()
            digital_pdf.close()
            blank_pdf.close()

        with patch("backend.run_gemini_vision_ocr", return_value="Scanned annexure ₹25,000") as mock_vision, \
             self.assertLogs("jurixai", level="INFO") as log_ctx:
            resp = self.client.post(
                "/upload",
                files={"file": ("mixed.pdf", mixed_bytes, "application/pdf")},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertIn("Digital page", data["extracted_text"])
            self.assertIn("Scanned annexure", data["extracted_text"])
            self.assertEqual(mock_vision.call_count, 1)

        joined_logs = "\n".join(log_ctx.output)
        self.assertIn("pages_processed=2", joined_logs)
        self.assertIn("ocr_pages=1", joined_logs)
        self.assertIn("ocr_engine=mixed", joined_logs)


if __name__ == "__main__":
    unittest.main()
