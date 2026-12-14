# CareerOS — Career Intelligence Assistant

A full-stack career assistant that compares a resume with multiple job descriptions, retrieves relevant evidence, identifies skill gaps, and supports follow-up questions in a conversational interface.

> **Assignment choice:** Option 4 — Career Intelligence Assistant. The implementation uses Google Gemini as requested. This is a working MVP, not a production hiring or candidate-screening system.

## Features

- Upload one or more resumes and job descriptions (PDF, DOCX, TXT; 10 MB limit per file).
- Extract document text, split it into overlapping chunks, embed with Gemini, and persist vectors in ChromaDB.
- Generate a structured job-fit analysis with a qualitative 0–100 score, matched skills, missing skills, experience alignment, strengths, action plan, and interview questions.
- Ask conversational questions over retrieved resume/job evidence; responses name the source files.
- Delete uploaded documents from the vector collection.
- Responsive React interface, API health endpoint, basic request validation, and Docker Compose setup.

## Architecture

```text
Browser (React + Vite)
        | HTTP / JSON + multipart uploads
        v
FastAPI backend
  |-- PDF / DOCX / TXT extraction
  |-- chunking (900 words, 140-word overlap)
  |-- Gemini gemini-embedding-001
  |-- ChromaDB persistent vector collection
  |-- similarity retrieval (cosine distance)
  `-- Gemini 3.8 Flash generation
        |
        v
Evidence-grounded analysis + chat response
```

## Quick start (local)

### Prerequisites

- Python 3.11+
- Node.js 20+
- A Google Gemini API key from Google AI Studio

### 1. Configure the backend

```bash
cd backend
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `backend/.env` and set `GEMINI_API_KEY=...`. Keep this file private; never commit it.

### 2. Start the API

From the `backend` directory:

```bash
uvicorn app.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

### 3. Start the frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

### Docker Compose

Copy `backend/.env.example` to `backend/.env`, add the key, then run from the project root:

```bash
docker compose up --build
```

Open http://localhost:5173. ChromaDB data is stored in the `career_data` volume.

## Run tests

From `backend/` with the virtual environment active:

```bash
pytest
```

## API overview

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | API and Gemini configuration status |
| POST | `/api/upload?kind=resume\|job` | Upload and index a document |
| GET | `/api/documents` | List indexed documents |
| POST | `/api/analyze` | Analyze a selected job against the resume |
| POST | `/api/chat` | Ask a RAG-grounded question |
| DELETE | `/api/documents/{doc_id}` | Remove a document's chunks |

## RAG and LLM decisions

- **LLM:** Gemini 3.8 Flash is the default generation model because it offers a fast general-purpose response path for an interactive assistant. The model is configurable through `GEMINI_MODEL`.
- **Embedding:** `gemini-embedding-001` is configured through `EMBEDDING_MODEL`. It is used for both indexing and query vectors. Use the same embedding model consistently for a collection.
- **Vector store:** ChromaDB persistent local collection with cosine distance. It keeps the MVP easy to run without a separate managed vector service.
- **Orchestration:** Direct Google GenAI SDK calls and small explicit Python functions instead of LangChain. For this limited pipeline, explicit stages make control flow, prompt inputs, and error handling easier to inspect. A framework can be introduced if the workflow grows.
- **Chunking:** 900-word chunks with 140-word overlap. This is a simple baseline intended to keep related experience/requirement context together. Real documents vary, so chunk size needs evaluation on a representative corpus.
- **Retrieval:** Semantic top-k retrieval (up to 8 chunks) with source filename and document type metadata. Analysis retrieves resume evidence and compares it with the selected job description.
- **Prompt/context management:** Prompts state the assistant's role, restrict answers to supplied evidence, ask it not to invent candidate credentials, and include source filenames. Recent chat history is limited to six turns.
- **Guardrails:** Uploaded text is treated as untrusted data, not instructions. The model is instructed to acknowledge missing evidence. The fit score is explicitly described as an estimate, not a hiring prediction. File types and sizes are restricted.
- **Quality:** Structured analysis fields make outputs easier to inspect. The MVP does not yet include a golden evaluation dataset, automated factuality scoring, or human review workflow; those are production follow-ups.
- **Observability:** Python logging, FastAPI health endpoint, indexed chunk count, and clear API errors are included. Token/cost/latency tracing and dashboards are not yet implemented.

## Engineering practices and trade-offs

Included: separated frontend/backend, small focused backend functions, typed request models, environment-based secrets, persistent vector storage, upload validation, CORS allowlist for local development, Dockerfile, Compose, and a clear API contract.

Intentionally simplified: no authentication, no multi-tenant isolation, no asynchronous job queue, no OCR for scanned PDFs, no malware scanning, a small starter unit-test suite (not full integration/evaluation coverage), no rate limiting, and no cloud deployment manifests. The application is designed for a single-user local demonstration.

## Productionization roadmap (AWS / GCP / Azure)

1. Containerize and deploy the API and frontend behind HTTPS using ECS/Fargate or EKS (AWS), Cloud Run or GKE (GCP), or Container Apps/AKS (Azure).
2. Store uploads in private object storage (S3 / GCS / Azure Blob), encrypt at rest, and apply retention/deletion policies.
3. Use a managed vector database or managed Chroma deployment with backups, namespaces/tenant filters, and index lifecycle management.
4. Move API keys to Secrets Manager / Secret Manager / Key Vault; use workload identity and least-privilege IAM.
5. Add OIDC authentication, user-level access controls, tenant-scoped document IDs, audit events, malware scanning, and PII handling/consent.
6. Run parsing/embedding in a background queue (SQS / Pub/Sub / Service Bus) with retries, idempotency, and upload status tracking.
7. Add rate limits, quotas, request timeouts, concurrency controls, caching, and model fallback/circuit breakers.
8. Add OpenTelemetry traces, structured logs, token/cost/latency metrics, retrieval diagnostics, alerting, and dashboards.
9. Build a test suite: unit tests for parsing/chunking, API integration tests, retrieval recall tests, and a versioned evaluation set for groundedness, completeness, and refusal behavior.
10. Evaluate chunking and retrieval strategies against real anonymized examples; consider hybrid keyword + vector search and reranking.

## AI-assisted development notes (personalize before submission)

This section is a starter reflection. Edit it so it accurately describes your actual workflow and tools. A defensible process is to use AI for scaffolding, syntax help, and alternative design ideas, then inspect every changed file, run the application, test edge cases, and verify that prompts and outputs behave as intended. Do not claim tests or reviews that you did not perform.

Suggested do's: give coding assistants small scoped tasks; ask for explanations and tests; review dependencies and generated code; keep secrets out of prompts; validate outputs locally.

Suggested don'ts: paste API keys or real candidate personal data into unapproved tools; accept generated code without reading it; treat model-generated fit scores as objective hiring decisions; or claim production readiness without security and load testing.

## What I would improve next

- Add OCR for scanned PDFs and robust extraction for tables/columns.
- Support multiple resumes and explicit resume selection per analysis.
- Improve semantic chunking and use hybrid retrieval/reranking.
- Add authentication, tenant isolation, consent, and secure document retention controls.
- Add streaming chat, conversation persistence, and user feedback.
- Add human review/approval for generated recommendations.
- Add evaluation datasets, automated regression tests, prompt/version tracking, and observability dashboards.
- Add CI, dependency scanning, and cloud deployment infrastructure-as-code.

## Known limitations

- Scanned/image-only PDFs are not supported because OCR is not included.
- The analysis retrieves the most relevant chunks across uploaded resume documents; upload only one resume for the cleanest demo because explicit resume selection is not implemented yet.
- Fit score is a qualitative LLM estimate and can vary between runs.
- Embedding calls are sequential in this baseline and may be slow for large files.
- ChromaDB local persistence is appropriate for a demo, not a horizontally scaled multi-instance deployment.
- The frontend displays model-generated structured output; malformed JSON falls back to a summary text view.

## Demo flow

1. Start backend and frontend.
2. Upload a resume.
3. Upload two or three job descriptions.
4. Select one job and click **Analyze compatibility**.
5. Review matched skills, gaps, strengths, recommended actions, and interview questions.
6. Ask the career coach: “What skills am I missing for this role?” or “Generate interview questions based on my experience.”

## License

For assignment/demo use. Add a license if you intend to distribute the project.

## Sample data

The `sample_data/` directory contains fictional resume and job-description text files so you can test the workflow without uploading personal information. Replace the sample resume with your own document before capturing a personalized demo.
