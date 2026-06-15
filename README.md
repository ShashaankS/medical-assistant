# Medical Necessity Assistant

Clinical AI for UAE healthcare providers. Answers medical coding and necessity questions by retrieving and citing exact passages from ingested clinical guidelines. Every answer is grounded in a retrieved chunk — the LLM cannot answer from memory alone.

**Stack:** FastAPI · Supabase (pgvector) · `BAAI/bge-base-en-v1.5` (local, 768d) · `gemini-2.5-flash-lite`

---

## Setup

**Prerequisites:** Python 3.11+, a Supabase project with `pgvector` enabled, a Gemini API key.

```bash
git clone <repo-url> && cd medical-assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # fill in SUPABASE_URL, SUPABASE_SERVICE_KEY, GEMINI_API_KEY
```

**Database** — run `supabase/migrations/001_init.sql` in the Supabase SQL editor (or `supabase db push`).

**Ingest documents** — place PDFs in `/documents/`, then:

```bash
python scripts/ingest_documents.py
```

Filename-to-source mapping (substring match):

| Filename contains | Source |
|---|---|
| `ama` | AMA 2021 E/M Office Outpatient |
| `1997` / `cms` | 1997 CMS E/M Documentation Guidelines |
| `coding_process` / `jawda` | Clinical Coding Process Review (JAWDA) |
| `jawda_cert` | JAWDA Data Certification 2026 Part IX |
| `haad` | HAAD Coding Manual (Abu Dhabi) |

**Run:**

```bash
uvicorn app.main:app --reload
pytest tests/ -v
```

---

## API

### Ask a clinical question

```bash
curl -X POST http://localhost:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What documentation is required for a 99214 visit?", "guideline_type": "em_coding"}'
```

```json
{
  "answer": "For 99214, the clinician must document either moderate medical decision making or at least 30 minutes of total time. Moderate MDM requires at least two of: multiple chronic conditions, prescription drug management, or review of external test results.",
  "citation": {
    "source": "AMA 2021 E/M Office Outpatient",
    "section": "Medical Decision Making",
    "page": 15
  },
  "confidence": 0.8721
}
```

When no chunk clears the confidence threshold, the LLM is not called and a safe fallback is returned:

```json
{
  "answer": "The provided clinical guidelines do not contain sufficient information to answer this question. Please consult the relevant guideline directly.",
  "citation": null,
  "confidence": 0.0
}
```

### Analyze an encounter

```bash
curl -X POST http://localhost:8000/v1/analyze-encounter \
  -H "Content-Type: application/json" \
  -d '{
    "visit_type": "office",
    "chief_complaint": "Hypertension follow-up",
    "diagnoses": ["I10 Essential hypertension", "E11.9 Type 2 diabetes"],
    "procedures": ["99214"],
    "billed_code": "99214",
    "documentation": {
      "HPI": "Patient presents with elevated BP for two weeks. Reports morning headaches. No chest pain. Medication compliance good. Last visit three months ago.",
      "exam": "BP 148/92, HR 78. Alert and oriented. Regular rate and rhythm. No murmurs. Clear bilaterally.",
      "assessment": "Hypertension with moderate complexity MDM. Cardiovascular risk warrants close monitoring. Prescription adjustment required."
    }
  }'
```

```json
{
  "code_supported": true,
  "documentation_gaps": [],
  "denial_risk": "low",
  "answer": "The 99214 code is supported. Moderate MDM is established by management of two chronic conditions, prescription drug management, and review of external data.",
  "citation": {
    "source": "AMA 2021 E/M Office Outpatient",
    "section": "Medical Decision Making",
    "page": 15
  },
  "confidence": 0.8914
}
```

---

## Document Processing and Retrieval

**Ingestion.** Each PDF is parsed page-by-page with `pdfplumber`. Section headers are detected with regex patterns (all-caps lines, numbered headings, Roman numerals, `Section`/`Chapter` keywords) and carried forward until a new header appears. Pages are split with a 400-token / 50-token-overlap sliding window, sized using the same `AutoTokenizer` as the embedding model to avoid overflow. Chunks under 50 tokens are dropped. Each chunk is stored with its source, section, page, `guideline_type`, and a `priority_weight` used at retrieval.

**Retrieval.** Queries are embedded with `BAAI/bge-base-en-v1.5` prefixed by the BGE instruction string (asymmetric retrieval). Embeddings are LRU-cached per query string. The `match_chunks` Postgres function filters by `cosine_similarity > 0.55` and ranks by `similarity × priority_weight`, so source authority is factored into ranking inside the DB before any result crosses the wire. Retrieved chunks must clear a confidence gate (best similarity ≥ 0.55) before the LLM is invoked.

**Synthesis.** Gemini receives the question and the raw chunk text. The prompt forbids outside knowledge, caps the answer at four sentences, and requires a structured citation (`[Source: ..., Section: ..., Page: ...]`). If the model returns `INSUFFICIENT_CONTEXT`, the fallback response is returned. Parsed citations are validated for completeness before the response is sent.

---

## 1997 vs 2021 Guideline Supersession

The 1997 CMS framework selects E/M code level by documented history and exam elements. The 2021 AMA revision replaced this with Medical Decision Making complexity or total encounter time — the same CPT code (e.g. 99214) has different requirements under each framework.

**Implementation:**

- **Ingest time.** Any AMA 2021 chunk containing a CPT code from 99202–99215 is stored with `priority_weight = 10.0`. All other chunks use source-level weights (JAWDA: 5.0, HAAD: 3.0, default: 1.0). This biases the vector search ranking toward AMA 2021 content when those codes appear in the retrieved context.

- **Query time.** If the user's question contains any of those nine CPT codes, retrieved chunks are filtered to AMA 2021 only before synthesis. If no AMA 2021 chunks were retrieved, the full list is kept as a fallback.

- **Ordering.** The confidence gate runs on the unfiltered retrieved set, so the AMA filter cannot turn a confident query into a no-answer response due to chunk-count reduction. The filter is applied only after the gate passes.

---

## What I'd Improve with More Time

- **Re-ingestion support.** Deduplication is by source name only — there is no way to update a guideline without manually deleting its rows. Content hashing per chunk plus a `--force` flag would fix this.
- **Hybrid search.** Pure vector search misses exact-match queries (e.g. `"99214"`). Combining BM25 (`to_tsvector` in Postgres) with dense retrieval via Reciprocal Rank Fusion would improve precision on code-specific questions.
- **Better section detection.** The regex approach breaks on custom PDF formatting. Using `pdfplumber`'s font-size metadata to identify headers by visual weight would be more robust.
- **Evaluation pipeline.** No automated way to measure retrieval quality or answer faithfulness. Adding RAGAS with a golden QA set per guideline would catch regressions on prompt or model changes.
- **Rate limiting and audit trail.** Needed for HAAD/JAWDA compliance in production — the current `/ask` endpoint is unthrottled and logs only a hashed query, not the full input.
