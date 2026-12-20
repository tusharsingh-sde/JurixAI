<div align="center">

# ⚖️ JurixAI

**Statute-grounded Indian legal intelligence — streaming PDF/OCR review, multi-file analysis, and RAG over 19 bare acts, deployed on Azure Container Apps.**

[![Live App](https://img.shields.io/badge/Live_Demo-jurix--ai.vercel.app-000000?style=flat-square&logo=vercel&logoColor=white)](https://jurix-ai.vercel.app)
[![Release](https://img.shields.io/github/v/release/tusharsingh-sde/JurixAI?style=flat-square&color=2563eb)](https://github.com/tusharsingh-sde/JurixAI/releases)
[![GHCR](https://img.shields.io/badge/Container-ghcr.io%20v3-24292f?style=flat-square&logo=github&logoColor=white)](https://github.com/tusharsingh-sde/JurixAI/pkgs/container/jurixai-backend)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](#tech-stack)
[![React + Vite](https://img.shields.io/badge/React_19_+_Vite-646CFF?style=flat-square&logo=vite&logoColor=white)](#tech-stack)
[![Azure Container Apps](https://img.shields.io/badge/Azure_Container_Apps-0078D4?style=flat-square&logo=microsoftazure&logoColor=white)](#-production-deployment)

[**Live Demo**](https://jurix-ai.vercel.app) · [**Walkthrough**](#product-walkthrough) · [**Architecture**](#architecture) · [**Knowledge Base**](#-legal-knowledge-base) · [**Local Setup**](#-local-development) · [**Deploy**](#-production-deployment)

<br />

<img src="docs/jurixai-1.webp" alt="JurixAI dark-mode landing and query workspace featuring statute coverage badges, voice and document upload inputs, quick-start prompts, and Private Session toggle" width="100%" />

<p><em><strong>Landing &amp; Query Workspace</strong> — Dark-mode interface featuring statute coverage badges (BNS, BNSS, IPC), staged multi-file document composer, voice input, quick-start legal prompts, and one-click Private Session mode.</em></p>

</div>

---

## Overview

JurixAI is a deployed legal intelligence assistant for the **Indian legal system**. It answers citizen-level legal questions grounded in **19 indexed bare acts and statutes**, ingests up to **30 MB** PDFs and photographed legal records through a streaming PDF + dual-engine OCR pipeline (Tesseract + Gemini Vision), and persists session history behind Supabase OAuth2 PKCE, with a rate-limited Guest Mode for anonymous use.

### Core Capabilities

- **Statute-grounded RAG with an Applicability Guard** — Retrieves from **6,994 semantic chunks** across 19 Indian statutes (`RAG_CANDIDATE_K=25` → `RAG_TOP_K=8`, `RAG_MAX_DISTANCE=1.15`, `MAX_RAG_CONTEXT_CHARS=7500`) and checks whether the retrieved statute actually governs the user's contract or jurisdiction instead of blindly overriding the terms of an uploaded document.
- **Streaming PDF & dual-engine OCR** — Streams multi-page PDFs page-by-page via `pypdfium2` with early-exit truncation at **30,000 characters** (`MAX_OCR_PAGES=10`). Scanned pages, certificates, and stamped documents fall back to **Tesseract (eng + hin)** and **Gemini Vision**, with an automatic **anti-recitation structured retry** (`ocr_mode=structured_fallback`) when Gemini returns a `RECITATION` block on formal legal boilerplate.
- **Staged multi-file composer with fair-share budgeting** — Attach multiple `.pdf`, `.jpg`, `.jpeg`, `.png`, and `.webp` files via picker or drag-and-drop with client-side guards (**30 MB per file**, **60 MB per batch**). Uploads run **sequentially** to protect container RAM, show a `Truncated at 30k chars` badge when capped, and are combined with **iterative water-filling fair-share budgeting** so a short document is never crowded out by one long PDF.
- **Race-condition-safe session switching** — Epoch-guarded async state (`viewEpochRef` + `chatAbortRef`): in Guest Mode, `+ New chat` aborts in-flight requests immediately; in Authenticated Mode, the active `/chat` call is detached so it still persists to Supabase while the sidebar silently refreshes, without leaking a stale answer into the new chat.
- **Trilingual "Legal Saathi" persona** — Responds in English, Hindi (Devanagari), or Hinglish without script mixing, detects distress, and structures advice as *Fastest Exit → Statutory Grounding → Smart Alternatives*. Output is sanitized of internal source tags, with closed-book guardrails against fabricated clauses and ungrounded section citations.
- **Abuse & cost guardrails** — Global daily kill-switch (`250 req/day`, UTC reset), per-IP guest limits, small-talk RAG bypass, chunked HTTP `413` early abort, magic-byte file verification, and a `25M`-pixel decompression-bomb guard.

---

## Product Walkthrough

### Statute-Grounded Legal RAG

<img src="docs/jurixai-2.webp" alt="JurixAI bilingual English and Hinglish legal Q&A answering a police FIR jurisdiction refusal with Zero FIR rights under BNSS vs CrPC, emergency helplines, and actionable next steps" width="100%" />

*Bilingual (English/Hinglish) statutory Q&A — answering a police FIR jurisdiction refusal with **Zero FIR** rights under **BNSS** (vs. CrPC), emergency helplines (`1930`, `112`), and actionable next steps.*

### Document & OCR Review

<img src="docs/jurixai-3.webp" alt="JurixAI PDF and OCR notice review with Security Deposit Refund.pdf attachment card, active-document topbar indicator, extracted parties, Rs 66,400 disputed amount, 15-day deadline, and Indian Contract Act and BNS/IPC grounding" width="100%" />

*End-to-end PDF/OCR ingestion — extracting parties, the disputed amount, contractual deadlines, and applicable statutory grounding, while keeping the document attached for multi-turn follow-ups.*

---

## Architecture

```mermaid
flowchart TD
    subgraph Frontend["Frontend — Vercel"]
        A["React 19 + Vite SPA<br/>Staged Multi-File Composer<br/>30MB/60MB Guard · Epoch State"]
    end

    subgraph Auth["Auth & Persistence — Supabase"]
        B["OAuth2 PKCE<br/>Google + GitHub"]
        C["PostgreSQL + RLS<br/>Sessions & Messages"]
    end

    subgraph Backend["Backend — Azure Container Apps (v3)"]
        D["FastAPI + Uvicorn<br/>Non-root · 1 vCPU / 2 GiB"]
        E["SlowAPI Rate Limiter<br/>Global Daily Cap"]
        F["ChromaDB<br/>6,994 Legal Vectors"]
        G["SentenceTransformer<br/>all-MiniLM-L6-v2 (Offline)"]
        H["Streaming PDF & OCR<br/>pypdfium2 · Tesseract · Gemini Vision"]
    end

    I["Google Gemini API<br/>4-Model Cascade + Anti-Recitation Retry"]

    A -->|"REST API (Sequential /upload, /chat)"| D
    A -->|"PKCE Flow"| B
    D -->|"JWT Verify"| B
    D -->|"Persist"| C
    D --> E
    D -->|"Top-K Search (k=25 → 8)"| F
    F --> G
    D -->|"Digital / Scanned / Image"| H
    H -->|"Structured Fallback OCR"| I
    D -->|"Grounded Prompt + Doc Context (≤30k)"| I
```

### Engineering Highlights

| Area | Implementation |
|:-----|:---------------|
| **Vector store** | 6,994 chunks × 384-dim (`all-MiniLM-L6-v2`) in persistent ChromaDB (42.3 MB). The embedding model is baked into the Docker image (`HF_HUB_OFFLINE=1`) for deterministic offline inference. |
| **Chunking & retrieval** | `chunk_size=750`, `chunk_overlap=120`. Retrieves `RAG_CANDIDATE_K=25`, filters to `RAG_TOP_K=8` under `RAG_MAX_DISTANCE=1.15`, capped at `MAX_RAG_CONTEXT_CHARS=7500`. Scanned/empty PDFs are purged before indexing. |
| **Streaming PDF & OCR** | `pypdfium2` page-by-page streaming within a 2 GiB container budget. `MAX_UPLOAD_MB=30`, `MAX_DOC_CONTEXT_CHARS=30000`, `MAX_OCR_PAGES=10`. Tesseract (`eng+hin`) + Gemini Vision fallback, with an immediate structured-extraction retry on `RECITATION`. |
| **Multi-file composer** | Sequential `/upload` queue with per-pill `AbortController` cancel/retry, custom or default review prompts, truncation badges, and water-filling fair-share budgeting across files (≤ 30,000 chars combined). |
| **Async state integrity** | `viewEpochRef` + `chatAbortRef` stop stale in-flight `/chat` responses from landing in a newly opened chat, while authenticated sessions still persist in the background. |
| **RAG bypass & safety** | Short non-legal small talk skips ChromaDB entirely (minimal prompt, lower token cost). The output sanitizer strips internal tags and blocks ungrounded statutory citations. |
| **Model cascade** | `gemini-3.1-flash-lite` → `gemini-3.5-flash-lite` → `gemini-4-hydrogen` → `gemini-3.8-flash`, with automatic failover. |
| **Auth & abuse protection** | Dual Supabase clients (Anon for PKCE user auth, Secret for server-side access), JWT verification on protected routes, global daily cap (`250/day`), guest IP limits (`5/10min`, `15/day`), message caps (`1,500` guest / `4,000` authed), chunked `413` early abort, magic-byte validation (PDF, PNG, JPEG, WebP), `25M`-pixel bomb guard. |
| **Container** | `python:3.11-slim`, non-root UID 1000, ~`973 MB` image content (`ghcr.io/tusharsingh-sde/jurixai-backend:v3`), scale-to-zero `0–2` replicas on Azure Container Apps. |

---

## Tech Stack

| Layer | Technology | Purpose |
|:------|:-----------|:--------|
| **Frontend** | React 19, Vite 8, Lucide React, custom CSS3 | Responsive SPA, staged multi-file composer, upload-guard modal, inline markdown renderer |
| **Backend** | FastAPI 0.115+, Uvicorn 0.34+, SlowAPI | Async REST API, streaming uploads, rate limiting |
| **RAG** | LangChain Chroma, SentenceTransformers (`all-MiniLM-L6-v2`) | Local vector similarity search across 19 Indian statutes |
| **LLM & Vision** | Google Gemini API (4-model cascade + Vision OCR) | Statute-grounded Q&A and anti-recitation document OCR |
| **Document parsing** | `pypdfium2`, `pytesseract`, Pillow | Low-RAM streaming PDF rendering, digital text extraction, OCR fallback (eng + hin) |
| **Auth & DB** | Supabase (Auth + PostgreSQL) | OAuth2 PKCE (Google/GitHub), RLS-protected session and message persistence |
| **Infrastructure** | Vercel, Azure Container Apps (Central India), GHCR | Hosted frontend + scale-to-zero containerized backend |
| **Testing** | pytest — `63` tests across 3 modules | Auth, abuse limits, upload safety, OCR/streaming caps, data integrity |

---

## 📚 Legal Knowledge Base

19 Indian statutes and bare acts, totaling **6,994 semantic chunks** (42.3 MB persistent vector store):

| Statute / Document | Chunks | Coverage |
|:---|:---:|:---|
| `constitution-of-india.pdf` | **1,859** | Fundamental Rights (Arts. 14, 19, 21, 22), Writs (Art. 32/226), Directive Principles |
| `Bharatiya_Nagarik_Suraksha_Sanhita,_2023.pdf` | **1,495** | BNSS 2023 — Arrest, FIR (Sec. 173), bail, trials |
| `IPC.pdf` | **858** | Indian Penal Code 1860 — Criminal offences, definitions, penalties |
| `BNS2023.pdf` | **811** | Bharatiya Nyaya Sanhita 2023 — Modern criminal law replacing IPC |
| `BSA2023.pdf` | **343** | Bharatiya Sakshya Adhiniyam 2023 — Digital evidence, admissibility |
| `Motor Vehicles (Amendment) Act, 2019.pdf` | **234** | Traffic penalties, challans, compensation, licensing |
| `Consumer_Handbook.pdf` | **204** | Consumer Protection Act 2019 — Defective goods, e-commerce |
| `negotiable-instrument-act.pdf` | **185** | NI Act 1881 — Section 138 cheque bounce, 15-day timelines |
| `payment of wages.pdf` | **158** | Payment of Wages Act 1936 — Unlawful deductions, remedies |
| `COMPARATIVE-TABLE-OF-IPC-1860-BNS-2023...pdf` | **129** | Direct IPC → BNS section mapping table |
| `RTI-Act_English.pdf` | **124** | Right to Information Act 2005 — 30-day timelines, appeals |
| `258.pdf` *(Special Marriage Act, 1954)* | **118** | Civil marriage, 30-day notice, divorce |
| `29 - The Hindu Marriage Act, 1955.pdf` | **117** | Conjugal rights, mutual divorce, maintenance |
| `COMPARATIVE-TABLE-OF-CRPC-1973-BNSS-2023...pdf` | **111** | Direct CrPC → BNSS section mapping table |
| `Model-Tenancy-Act_2021.pdf` | **108** | Tenancy rights, deposit caps, eviction bounds |
| `POSH_act.pdf` | **69** | Sexual Harassment at Workplace Act 2013 |
| `protection_of_women_from_domestic_violence_act,.pdf` | **64** | Domestic Violence Act 2005 — Protection orders |
| `cyber_law.pdf` | **6** | IT Act 2000 — Identity theft (Sec. 66C/66D) |
| `Section_105_in_The_Transfer_Of_Property_Act_1882.PDF` | **1** | Leases of immovable property |
| **Total** | **6,994** | **42.3 MB persistent vector store** |

---

## 📁 Project Structure

```text
JurixAI_core/
├── backend/
│   ├── backend.py                  # FastAPI app — auth, RAG, streaming PDF/OCR, guardrails
│   ├── build_database.py           # PDF audit & ChromaDB indexing pipeline
│   ├── query_db.py                 # CLI vector database query tool
│   ├── requirements.txt            # Pinned Python dependencies
│   ├── Dockerfile                  # Non-root hardened container (Azure + HF Spaces ready)
│   ├── .dockerignore               # Excludes .venv, raw legal_data, caches
│   ├── .env.example                # Documented environment variable template
│   ├── legal_data/                 # 19 audited Indian law PDFs (excluded from image)
│   ├── Jurixai_db/                 # Canonical ChromaDB vector store (6,994 vectors)
│   └── tests/
│       ├── test_auth_and_abuse.py  # Rate limits, daily caps, small talk, sanitizer, tokens
│       ├── test_data_layer.py      # Supabase persistence, sessions, history
│       └── test_upload_safety.py   # Magic bytes, 30MB cap, decompression bombs, OCR/streaming
│
├── frontend/
│   ├── index.html                  # SPA entry with dark canvas metadata
│   ├── vite.config.js              # Vite dev server & production build config
│   ├── package.json                # Node dependencies (React 19, Vite 8)
│   ├── public/                     # Static assets (lady-justice.png)
│   └── src/
│       ├── main.jsx                # React DOM mount
│       ├── App.jsx                 # Chat state, sequential uploads, viewEpochRef race guards
│       ├── styles.css              # Cobalt-dark theme + mobile responsive rules
│       ├── components/
│       │   ├── InputBar.jsx        # Drag-and-drop staged multi-file composer & status pills
│       │   └── UploadLimitModal.jsx# Client-side 30 MB / 60 MB / format guard modal
│       ├── utils/
│       │   └── documentUpload.js   # File validation + water-filling fair-share 30k combiner
│       └── lib/supabase.js         # Supabase client (PKCE OAuth flow)
│
├── migrations/
│   └── 001_jurix.sql               # Idempotent Supabase PostgreSQL schema & RLS
│
├── docs/
│   ├── jurixai-1.webp              # Landing & Query Workspace screenshot
│   ├── jurixai-2.webp              # Statute-Grounded Legal RAG screenshot
│   └── jurixai-3.webp              # OCR Notice & PDF Review screenshot
│
├── docker-compose.yml              # Local backend orchestration
├── .dockerignore
├── .gitignore
└── README.md
```

---

## 🚀 Local Development

### Prerequisites

- **Python** 3.10+ (3.11 recommended for Docker parity)
- **Node.js** 18+ and **npm** or **pnpm**
- **Tesseract OCR** with `eng` and `hin` language data, if running the backend outside Docker
- **Google Gemini API key** — [Google AI Studio](https://aistudio.google.com/)
- **Supabase project** — [supabase.com](https://supabase.com/)

### 1. Database Migration

Open **Supabase Dashboard → SQL Editor** and run [`migrations/001_jurix.sql`](migrations/001_jurix.sql). It creates the `sessions` and `messages` tables with RLS policies, performance indexes, and document metadata columns.

### 2. Backend

```bash
cd backend
python -m venv .venv

# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

Create `backend/.env` from [`backend/.env.example`](backend/.env.example):

```env
# Required
GEMINI_API_KEY=your_gemini_api_key
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SECRET_KEY=your_supabase_service_role_key
SUPABASE_ANON_KEY=your_supabase_anon_public_key
ALLOWED_ORIGINS=http://localhost:5173,http://localhost:3000

# Model cascade & retrieval
GEMINI_MODELS=gemini-3.1-flash-lite,gemini-3.5-flash-lite,gemini-4-hydrogen,gemini-3.8-flash
RAG_CANDIDATE_K=25
RAG_TOP_K=8
RAG_MAX_DISTANCE=1.15
MAX_RAG_CONTEXT_CHARS=7500

# Document upload & OCR budgets
MAX_UPLOAD_MB=30
MAX_DOC_CONTEXT_CHARS=30000
MAX_OCR_PAGES=10

# Quota & rate limits
MAX_GLOBAL_DAILY_REQUESTS=250
GUEST_CHAT_PER_10MIN=5
GUEST_CHAT_PER_DAY=15
GUEST_UPLOAD_PER_HOUR=3
MAX_MESSAGE_CHARS=4000
MAX_GUEST_MESSAGE_CHARS=1500
```

```bash
python -m uvicorn backend:app --host 127.0.0.1 --port 8000 --reload
```

| Endpoint | URL |
|:---------|:----|
| API Base | `http://localhost:8000` |
| Swagger Docs | `http://localhost:8000/docs` |
| Health Probe | `http://localhost:8000/health` |
| Readiness Check | `http://localhost:8000/ready` |

### 3. Frontend

```bash
cd frontend
npm install
```

Create `frontend/.env`:

```env
VITE_API_URL=http://localhost:8000
VITE_SUPABASE_URL=https://your-project.supabase.co
VITE_SUPABASE_ANON_KEY=your_supabase_anon_public_key
```

```bash
npm run dev
```

Open `http://localhost:5173`. To test Google/GitHub sign-in locally, add `http://localhost:5173` under **Supabase Dashboard → Authentication → URL Configuration → Redirect URLs**.

---

## 📡 API Reference

### Health & Liveness

| Method | Path | Description |
|:-------|:-----|:------------|
| `GET` | `/health` | Dependency-free liveness probe → `{"status": "ok"}` |
| `GET` | `/ready` | ChromaDB readiness check → `{"status": "ready", "documents_loaded": 6994}` |

### Authentication & Sessions

| Method | Path | Description |
|:-------|:-----|:------------|
| `POST` | `/signup` | Account creation with email verification and anti-spoofing (`5/hour/IP`) |
| `POST` | `/login` | Supabase Anon credential verification → JWT (`10/min/IP`) |
| `POST` | `/logout` | Invalidate active token (`scope="local"`) |
| `GET` | `/sessions` | List saved conversations for the authenticated user |
| `GET` | `/sessions/{id}/messages` | Paginated message history ordered by sequence |
| `DELETE` | `/sessions/{id}` | Delete a conversation and its messages |

### Core RAG Chat — `POST /chat`

The global daily cap (`250 req/day`, HTTP `429` on exhaustion, UTC reset) is enforced before any model call.

| Scope | Rate Limit | Message Cap |
|:------|:-----------|:------------|
| Authenticated | `30/min/user` | `4,000` chars |
| Guest | `5/10min` + `15/day` per IP | `1,500` chars |

```json
{
  "message": "Compare the security deposit refund clause and legal notice deadlines.",
  "session_id": "optional-uuid",
  "document_text": "optional extracted or fair-share combined text (up to 30,000 chars)",
  "document_name": "lease_dossier.pdf, notice_scan.jpg",
  "guest_history": [
    {"role": "User", "content": "Previous question"},
    {"role": "JurixAI", "content": "Previous answer"}
  ]
}
```

### Document Upload & OCR — `POST /upload`

| Guard / Behavior | Configuration |
|:-----------------|:--------------|
| Max single file size | `MAX_UPLOAD_MB` (`30 MB` default), chunked `413` early abort |
| Client batch guard | `30 MB` per file / `60 MB` cumulative batch (uploaded sequentially) |
| Rate limits | `10/min/user` (authenticated) · `3/hour/IP` (guest) |
| Format verification | Magic-byte headers (`%PDF`, PNG, JPEG, WebP) |
| Image safety | `25M`-pixel decompression-bomb guard |
| Context & OCR caps | `30,000` extracted chars (`truncated` flag returned), `10` OCR pages max |
| Extraction cascade | `pypdfium2` digital text → Tesseract (`eng` + `hin`) / Gemini Vision (`structured_fallback` on `RECITATION`) |

---

## 🐳 Docker

### Local (docker-compose)

```bash
docker compose up -d
```

### Manual build

```bash
docker build -t jurixai-backend ./backend
docker run -p 8000:8000 --env-file backend/.env jurixai-backend
```

### Container specifications

| Property | Value |
|:---------|:------|
| Base image | `python:3.11-slim` |
| User | Non-root UID 1000 |
| Embedding model | Baked in at build time (`all-MiniLM-L6-v2`), `HF_HUB_OFFLINE=1` at runtime |
| Health check | 30s interval, 120s start period, HTTP probe on `/health` |
| Ports | `8000` (default), `7860` (Hugging Face Spaces) |
| Proxy headers | `--forwarded-allow-ips='*'` so rate limiting sees the real client IP |

---

## 🏭 Production Deployment

### Current infrastructure

| Component | Platform | Spec / Target |
|:----------|:---------|:--------------|
| **Frontend** | Vercel | [jurix-ai.vercel.app](https://jurix-ai.vercel.app) (auto-deploy from `main`) |
| **Backend** | Azure Container Apps (Central India) | `1.0 vCPU`, `2.0 GiB RAM`, scale-to-zero `0–2` replicas |
| **Container registry** | GitHub Container Registry | `ghcr.io/tusharsingh-sde/jurixai-backend:v3` |
| **Auth & database** | Supabase | OAuth2 PKCE (Google + GitHub) + PostgreSQL with RLS |

### Build, push & deploy the backend

```bash
# Build & push the tagged image to GHCR
docker build -t ghcr.io/tusharsingh-sde/jurixai-backend:v3 ./backend
docker push ghcr.io/tusharsingh-sde/jurixai-backend:v3
```

```powershell
# Roll out the new image on Azure Container Apps
az containerapp update `
  --name jurixai-backend `
  --resource-group jurixai-rg `
  --image ghcr.io/tusharsingh-sde/jurixai-backend:v3 `
  --set-env-vars "MAX_UPLOAD_MB=30" "MAX_DOC_CONTEXT_CHARS=30000" "MAX_OCR_PAGES=10"

# Verify readiness
Invoke-RestMethod "https://<your-containerapp-fqdn>/ready"
```

### Production environment variables

Set these on the container host. Store the keys as Container Apps secrets (referenced via `secretref`) rather than plain environment variables.

```env
GEMINI_API_KEY=...
SUPABASE_URL=...
SUPABASE_SECRET_KEY=...
SUPABASE_ANON_KEY=...
ALLOWED_ORIGINS=https://jurix-ai.vercel.app
GEMINI_MODELS=gemini-3.1-flash-lite,gemini-3.5-flash-lite,gemini-4-hydrogen,gemini-3.8-flash
MAX_GLOBAL_DAILY_REQUESTS=250
```

---

## 🧪 Testing

The backend suite has **63 automated unit and integration tests** across 3 pytest modules:

```bash
# Windows
backend\.venv\Scripts\pytest backend/tests

# Linux / macOS
cd backend && pytest tests

# Frontend production bundle check
cd frontend && npm run build
```

### Verified invariants

1. **Streaming PDF & OCR safety** — `30 MB` chunked early abort, magic-byte validation (PDF/PNG/JPEG/WebP), `25M`-pixel bomb guard, `30,000`-char early exit, `MAX_OCR_PAGES=10`, and the Gemini Vision anti-recitation retry.
2. **RAG & citation hygiene** — Small-talk RAG bypass, distance-filtered retrieval (`k=25 → 8`), internal source-tag stripping, and closed-book grounding checks.
3. **Abuse & auth defenses** — Global daily kill-switch with UTC rollover, guest IP rate limits, unconfirmed-signup anti-spoofing, and spoofed proxy-header protection.
4. **Data layer & frontend state** — Supabase session/message persistence, no legacy `6,000`-char truncation paths left, fair-share multi-document combination, and epoch-guarded session switching.

---

## ⚠️ Known Limitations

Deliberate trade-offs, listed up front:

- **Shared daily budget** — The `250 req/day` kill-switch is global across all users. It protects API cost, but the public demo returns `429` once the budget is spent, until the UTC rollover.
- **Cold starts** — Scale-to-zero (`0–2` replicas) keeps hosting cost near zero, but the first request after idle pays a cold start (~973 MB image, vector store load).
- **Bounded document context** — Extracted text is capped at `30,000` characters combined, and OCR at `10` pages per document. Truncation is surfaced (badge and `truncated` flag), never silent.
- **Sequential uploads** — Files upload one at a time to protect the 2 GiB container, so a large batch takes proportionally longer.
- **Static corpus** — The 19 statutes are an indexed snapshot built offline with `build_database.py`; amendments are not tracked automatically.
- **Informational only** — Not legal advice (see disclaimer below).

---

## ⚖️ Legal Disclaimer

> **JurixAI is an AI assistance tool built for informational and educational purposes only.**
> It does not constitute formal legal advice or establish an attorney-client relationship.
> Always consult a licensed advocate for critical legal proceedings, court litigation, or official filings.

---

## 👨‍💻 Author

**Tushar Singh** — [@tusharsingh-sde](https://github.com/tusharsingh-sde)  
*Full-Stack Engineer & AI/ML Practitioner*

Contributions, bug reports, and feature requests are welcome — [open an issue](https://github.com/tusharsingh-sde/JurixAI/issues) or submit a PR.

---

<div align="center">

**Built for accessible, statute-grounded, and practical Indian legal support.**

⭐ Star this repository if JurixAI helped you!

</div>
