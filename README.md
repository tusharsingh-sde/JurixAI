<div align="center">

# ⚖️ JurixAI

**Statute-grounded Indian legal intelligence — RAG, OCR document review, and rolling conversation memory in production.**

[![Live App](https://img.shields.io/badge/Live_Demo-jurix--ai.vercel.app-000000?style=flat-square&logo=vercel&logoColor=white)](https://jurix-ai.vercel.app)
[![Release](https://img.shields.io/github/v/release/tusharsingh-sde/JurixAI?style=flat-square&color=2563eb)](https://github.com/tusharsingh-sde/JurixAI/releases)
[![GHCR](https://img.shields.io/badge/Container-ghcr.io-24292f?style=flat-square&logo=github&logoColor=white)](https://github.com/tusharsingh-sde/JurixAI/pkgs/container/jurixai-backend)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](#tech-stack)
[![React + Vite](https://img.shields.io/badge/React_+_Vite-646CFF?style=flat-square&logo=vite&logoColor=white)](#tech-stack)
[![Azure Container Apps](https://img.shields.io/badge/Azure_Container_Apps-0078D4?style=flat-square&logo=microsoftazure&logoColor=white)](#architecture)

[**Live Demo**](https://jurix-ai.vercel.app) · [**Walkthrough**](#product-walkthrough) · [**Architecture**](#architecture) · [**Knowledge Base**](#-legal-knowledge-base) · [**Local Setup**](#-local-development) · [**Deploy**](#-production-deployment)

<br />

<img src="docs/jurixai-1.webp" alt="JurixAI dark-mode landing and query workspace featuring statute coverage badges, voice and document upload inputs, quick-start prompts, and Private Session toggle" width="100%" />

<p><em><strong>Landing &amp; Query Workspace</strong> — Main dark-mode interface featuring statute coverage badges (BNS, BNSS, IPC), voice and document upload inputs, quick-start legal prompts, and one-click Private Session mode.</em></p>

</div>

---

## What It Does

JurixAI is a production-deployed legal intelligence assistant for the **Indian Legal System**. It answers citizen-level legal questions grounded in **19 statutes and bare acts**, reviews uploaded legal documents with OCR fallback, and maintains rolling conversation memory across sessions — all behind OAuth2 PKCE auth with a generous free Guest Mode.

### Key Capabilities

- **Statute-grounded RAG** — 6,994 semantic chunks from 19 Indian acts (BNS, BNSS, BSA, IPC, CrPC, Constitution, NI Act, RTI, POSH, IT Act, and more) retrieved via ChromaDB similarity search.
- **OCR document review** — Upload FIRs, legal notices, summons, or agreements; automatic `pytesseract` fallback for scanned PDFs and images (English + Hindi).
- **Trilingual intelligence** — English, Hindi (Devanagari), and Hinglish without script mixing.
- **Empathetic "Legal Saathi" persona** — Detects distress, de-escalates panic, structures advice as *Fastest Exit → Statutory Grounding → Smart Alternatives*.
- **Input-token optimization** — Smart small-talk RAG bypass, tight context budgets, bounded history windows, and output token caps keep Gemini API costs predictable.
- **Production abuse guardrails** — Global daily kill-switch, per-IP guest rate limits, message length caps, and chunked upload safety with magic byte verification.

---

## Product Walkthrough

### Statute-Grounded Legal RAG

<img src="docs/jurixai-2.webp" alt="JurixAI bilingual English and Hinglish legal Q&A answering a police FIR jurisdiction refusal with Zero FIR rights under BNSS vs CrPC, emergency helplines, and actionable next steps" width="100%" />

*Demonstrates bilingual (English/Hinglish) statutory Q&A—answering a police FIR jurisdiction refusal query with **Zero FIR** rights under **BNSS** (vs. CrPC), emergency helplines (`1930`, `112`), and actionable next steps.*

### OCR Notice & PDF Review

<img src="docs/jurixai-3.webp" alt="JurixAI PDF and OCR notice review with Security Deposit Refund.pdf attachment card, active-document topbar indicator, extracted parties, Rs 66,400 disputed amount, 15-day deadline, and Indian Contract Act and BNS/IPC grounding" width="100%" />

*Showcases end-to-end PDF/OCR document ingestion with an attached document card (`Security Deposit Refund.pdf`) and active-document indicator—extracting key parties, the **₹66,400** disputed amount, a **15-day** deadline, and applicable statutes (**Indian Contract Act Sec. 73** & **BNS Sec. 316 / IPC 406**).*

---

## Architecture

```mermaid
flowchart TD
    subgraph Frontend["Frontend — Vercel"]
        A["React 19 + Vite SPA<br/>Gemini Dark Theme"]
    end

    subgraph Auth["Auth — Supabase"]
        B["OAuth2 PKCE<br/>Google + GitHub"]
        C["PostgreSQL<br/>Sessions & Messages"]
    end

    subgraph Backend["Backend — Azure Container Apps"]
        D["FastAPI + Uvicorn<br/>Non-root Container"]
        E["SlowAPI Rate Limiter<br/>Global Daily Cap"]
        F["ChromaDB<br/>6,994 Legal Vectors"]
        G["SentenceTransformer<br/>all-MiniLM-L6-v2"]
        H["Tesseract OCR<br/>English + Hindi"]
    end

    I["Google Gemini API<br/>Multi-model Fallback"]

    A -->|"REST API"| D
    A -->|"PKCE Flow"| B
    D -->|"JWT Verify"| B
    D -->|"Persist"| C
    D --> E
    D -->|"Similarity Search"| F
    F --> G
    D -->|"Scanned PDF/Image"| H
    D -->|"Augmented Prompt"| I
```

### Engineering Highlights

| Area | Implementation |
|:-----|:---------------|
| **Vector store** | 6,994 chunks × 384-dim (`all-MiniLM-L6-v2`) in persistent ChromaDB (42.3 MB) — model baked into Docker image at build time for offline inference |
| **Chunk calibration** | `chunk_size=750`, `chunk_overlap=120` — fits within the encoder's 256-token hard window; scanned/empty PDFs automatically purged before indexing |
| **RAG bypass** | Greetings and acknowledgements under 5 words with no legal keywords skip ChromaDB entirely for a lightweight conversational prompt (<500 chars) |
| **Context budgets** | `RAG_TOP_K=3` → `MAX_RAG_CONTEXT_CHARS=3500`; history capped to 4 turns × 700 chars; uploaded documents capped to 6,000 chars |
| **Model cascade** | `gemini-2.5-flash` → `gemini-3.5-flash-lite` → `gemini-3.8-flash` with automatic fallback; output capped at 1,024 tokens |
| **Auth** | Dual Supabase clients — Anon (PKCE user auth) + Secret (server-side RLS bypass); JWT verified on every protected route |
| **Abuse protection** | Global daily cap (250 req/day, UTC auto-reset), guest rate limits (5/10min + 15/day per IP), message length caps (1,500 chars guest / 4,000 chars authed), chunked 413 early abort, magic byte verification, 25M pixel decompression bomb guard |
| **Container** | Non-root UID 1000, `HF_HUB_OFFLINE=1`, `--proxy-headers --forwarded-allow-ips='*'`, 30s health checks, compatible with Hugging Face Spaces Docker SDK and Azure Container Apps |
| **Frontend** | Flagship Gemini-inspired dark theme (`#090D16`), ambient cobalt glow, Lady Justice artwork, frosted docks, responsive mobile layout — all custom CSS3, no framework |

---

## Tech Stack

| Layer | Technology | Purpose |
|:------|:-----------|:--------|
| **Frontend** | React 19, Vite 8, Lucide React, CSS3 | SPA with Gemini Dark Theme, responsive design |
| **Backend** | FastAPI 0.115+, Uvicorn 0.34+, SlowAPI | High-performance async API with rate limiting |
| **RAG** | LangChain Chroma, SentenceTransformers (`all-MiniLM-L6-v2`) | Vector similarity search over legal corpus |
| **LLM** | Google Gemini API (multi-model cascade) | Statute-grounded legal response generation |
| **OCR** | PyTesseract, pdfplumber, Pillow | Scanned PDF/image text extraction (Eng + Hin) |
| **Auth & DB** | Supabase (Auth + PostgreSQL) | OAuth2 PKCE, session persistence, RLS |
| **Deploy** | Vercel (frontend), Azure Container Apps (backend), GHCR | Zero-cost serverless production hosting |
| **CI** | GitHub Actions → GHCR → Azure Container Apps | Automated container build and deploy on push |
| **Testing** | pytest (37 tests across 3 modules) | Auth, abuse, upload safety, RAG optimization |

---

## 📚 Legal Knowledge Base

19 verified Indian statutes and bare acts totaling **6,994 semantic chunks** (42.3 MB persistent vector store):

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
| `Model-Tenancy-Act_2021.pdf` | **108** | Tenancy rights, 2-month deposit caps, eviction bounds |
| `POSH_act.pdf` | **69** | Sexual Harassment at Workplace Act 2013 |
| `protection_of_women_from_domestic_violence_act,.pdf` | **64** | Domestic Violence Act 2005 — Protection orders |
| `cyber_law.pdf` | **6** | IT Act 2000 — Identity theft (Sec. 66C/66D) |
| `Section_105_in_The_Transfer_Of_Property_Act_1882.PDF` | **1** | Leases of immovable property |
| **Total** | **6,994** | **42.3 MB persistent vector store** |

---

## 📁 Project Structure

```
JurixAI_core/
├── backend/
│   ├── backend.py              # FastAPI service — auth, RAG, guardrails, endpoints
│   ├── build_database.py       # PDF audit & ChromaDB indexing pipeline
│   ├── query_db.py             # CLI vector database query tool
│   ├── requirements.txt        # Pinned Python dependencies
│   ├── Dockerfile              # Non-root hardened container (HF Spaces + Azure ready)
│   ├── .dockerignore           # Build context exclusions
│   ├── .env.example            # Documented environment variable template
│   ├── legal_data/             # 19 audited Indian law PDFs (text-verified)
│   ├── Jurixai_db/             # Canonical ChromaDB vector store (6,994 vectors)
│   └── tests/
│       ├── test_auth_and_abuse.py    # Rate limits, daily caps, small talk, tokens
│       ├── test_data_layer.py        # Supabase persistence, sessions, history
│       └── test_upload_safety.py     # Magic bytes, decompression bombs, OCR caps
│
├── frontend/
│   ├── index.html              # SPA entry with dark canvas metadata
│   ├── vite.config.js          # Vite dev server & build config
│   ├── package.json            # Node dependencies (React 19, Vite 8)
│   ├── public/                 # Static assets (lady-justice.png)
│   └── src/
│       ├── main.jsx            # React DOM mount
│       ├── App.jsx             # Chat UI, guest history, document handling
│       ├── styles.css          # Flagship Gemini Dark Theme
│       └── lib/supabase.js     # Supabase client (PKCE flow)
│
├── migrations/
│   └── 001_jurix.sql           # Idempotent Supabase PostgreSQL schema & RLS
│
├── docs/
│   ├── jurixai-1.webp          # Landing & Query Workspace screenshot
│   ├── jurixai-2.webp          # Statute-Grounded Legal RAG screenshot
│   └── jurixai-3.webp          # OCR Notice & PDF Review screenshot
│
├── docker-compose.yml          # Local backend orchestration
├── .dockerignore               # Root build context exclusions
├── .gitignore
└── README.md
```

---

## 🚀 Local Development

### Prerequisites

- **Python** 3.10+ (3.11 recommended for Docker parity)
- **Node.js** 18+ and **pnpm** (or npm)
- **Google Gemini API Key** — [Google AI Studio](https://aistudio.google.com/)
- **Supabase Project** — [supabase.com](https://supabase.com/)

### 1. Database Migration

Open **Supabase Dashboard → SQL Editor** and run [`migrations/001_jurix.sql`](migrations/001_jurix.sql).  
This creates the `sessions` and `messages` tables with RLS policies, performance indexes, and persistent document columns.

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

# Optional — Quota & Token Budgets (defaults shown)
MAX_GLOBAL_DAILY_REQUESTS=250
GUEST_CHAT_PER_10MIN=5
GUEST_CHAT_PER_DAY=15
GUEST_UPLOAD_PER_HOUR=3
MAX_GUEST_MESSAGE_CHARS=1500
GEMINI_MAX_OUTPUT_TOKENS=1024
RAG_TOP_K=3
MAX_RAG_CONTEXT_CHARS=3500
MAX_HISTORY_MESSAGES=4
MAX_HISTORY_MSG_CHARS=700
MAX_DOC_CONTEXT_CHARS=6000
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
pnpm install
```

Create `frontend/.env`:

```env
VITE_API_URL=http://localhost:8000
VITE_SUPABASE_URL=https://your-project.supabase.co
VITE_SUPABASE_ANON_KEY=your_supabase_anon_public_key
```

```bash
pnpm dev
```

Open `http://localhost:5173` in your browser.

---

## 📡 API Reference

### Health & Liveness

| Method | Path | Description |
|:-------|:-----|:------------|
| `GET` | `/health` | Dependency-free liveness probe → `{"status": "ok"}` |
| `GET` | `/ready` | ChromaDB readiness check → `{"status": "ready", "documents_loaded": 6994}` |

### Authentication

| Method | Path | Rate Limit | Description |
|:-------|:-----|:-----------|:------------|
| `POST` | `/signup` | 5/hour/IP | Create account with email verification (min 8-char password, anti-spoofing) |
| `POST` | `/login` | 10/min/IP | Supabase Anon client credential verification → JWT |
| `POST` | `/logout` | — | Invalidate token (`scope="local"`) |

### Sessions & Conversations

| Method | Path | Description |
|:-------|:-----|:------------|
| `GET` | `/sessions` | List conversations for authenticated user |
| `GET` | `/sessions/{id}/messages` | Retrieve message history (paginated, ordered by sequence) |
| `DELETE` | `/sessions/{id}` | Delete session and associated messages |

### Core RAG Chat — `POST /chat`

**Global daily cap** enforced before any processing (HTTP 429 when reached, UTC auto-reset).

| Scope | Rate Limit | Message Length |
|:------|:-----------|:---------------|
| Authenticated | 30/min/user | 4,000 chars |
| Guest | 5/10min + 15/day per IP | 1,500 chars |

**Payload:**

```json
{
  "message": "What is the timeline for Section 138 notice?",
  "session_id": "optional-uuid",
  "document_text": "optional extracted text (capped at 6000 chars)",
  "document_name": "optional-filename.pdf",
  "guest_history": [
    {"role": "User", "content": "Previous question"},
    {"role": "JurixAI", "content": "Previous answer"}
  ]
}
```

### Document Upload — `POST /upload`

| Guard | Value |
|:------|:------|
| Max file size | `MAX_UPLOAD_MB` (default 8 MB), chunked 413 early abort |
| Rate limit (authed) | 10/min/user |
| Rate limit (guest) | 3/hour/IP |
| Format verification | Magic byte headers (`%PDF`, PNG, JPEG) |
| Image safety | 25M pixel decompression bomb guard |
| Page cap | 30 pages max |
| OCR fallback | Automatic via `pytesseract` for non-text PDFs and images |

---

## 🐳 Docker Deployment

### Local (docker-compose)

```bash
docker compose up -d
```

### Manual Build

```bash
docker build -t jurixai-backend ./backend
docker run -p 8000:8000 --env-file backend/.env jurixai-backend
```

### Container Specifications

| Property | Value |
|:---------|:------|
| Base image | `python:3.11-slim` |
| User | Non-root UID 1000 |
| Embedding model | Baked at build time (`all-MiniLM-L6-v2`), `HF_HUB_OFFLINE=1` at runtime |
| Health check | 30s interval, 120s start period, HTTP probe on `/health` |
| Ports | 8000 (default), 7860 (Hugging Face Spaces) |
| Proxy headers | `--forwarded-allow-ips='*'` for real client IP rate limiting |

---

## 🏭 Production Deployment

### Current Infrastructure

| Component | Platform | URL |
|:----------|:---------|:----|
| **Frontend** | Vercel | [jurix-ai.vercel.app](https://jurix-ai.vercel.app) |
| **Backend** | Azure Container Apps | Auto-deployed from GHCR |
| **Container Registry** | GitHub Container Registry | `ghcr.io/tusharsingh-sde/jurixai-backend` |
| **Auth & Database** | Supabase | OAuth2 PKCE (Google + GitHub providers) |

### Deploy Pipeline

```
Push to main → GitHub Actions → Build & Push to GHCR → Azure Container Apps auto-pull
```

### Production Environment Variables

Set these in your Azure Container Apps (or any container host) environment:

```env
GEMINI_API_KEY=...
SUPABASE_URL=...
SUPABASE_SECRET_KEY=...
SUPABASE_ANON_KEY=...
ALLOWED_ORIGINS=https://jurix-ai.vercel.app
GEMINI_MODELS=gemini-2.5-flash,gemini-3.5-flash-lite,gemini-3.8-flash
MAX_GLOBAL_DAILY_REQUESTS=250
```

---

## 🧪 Testing

37 unit tests across 3 modules covering auth, abuse prevention, RAG optimization, and data integrity:

```bash
backend\.venv\Scripts\pytest backend/tests
```

```text
============================= test session starts =============================
platform win32 -- Python 3.14.0, pytest-9.2.0, pluggy-1.7.0
collected 37 items

backend\tests\test_auth_and_abuse.py ......................              [ 59%]
backend\tests\test_data_layer.py .........                               [ 83%]
backend\tests\test_upload_safety.py ......                               [100%]

======================= 37 passed, 7 warnings in 11.48s =======================
```

### Verified Invariants

1. **Global daily kill-switch** — Exact 429 when budget reached; automatic UTC rollover
2. **Small-talk RAG bypass** — Greetings skip ChromaDB; minimal prompt (<500 chars)
3. **Context budget capping** — History: 4 turns × 700 chars; documents: 6,000 chars; RAG: 3,500 chars
4. **Guest shield** — Rate-limited 5/10min + 15/day; message cap 1,500 chars; zero DB writes
5. **Anti-spoofing** — Unconfirmed signups block account pre-hijacking; spoofed headers can't bypass IP limits
6. **Upload safety** — Magic bytes, chunked early abort, OCR page caps, decompression bomb protection

---

## ⚖️ Legal Disclaimer

> **JurixAI is an AI assistance tool built for informational and educational purposes only.**
> It does not constitute formal legal advice or establish an attorney-client relationship.
> Always consult a licensed advocate for critical legal proceedings, court litigation, or official filings.

---

## 👨‍💻 Author

**Tushar Singh** — [@tusharsingh-sde](https://github.com/tusharsingh-sde)  
*Full-Stack Engineer & AI/ML Practitioner*

Contributions, bug reports, and feature requests welcome — [open an issue](https://github.com/tusharsingh-sde/JurixAI/issues) or submit a PR.

---

<div align="center">

**Built with ❤️ for accessible, transparent, and empathetic Indian legal support.**

⭐ Star this repository if JurixAI helped you!

</div>
