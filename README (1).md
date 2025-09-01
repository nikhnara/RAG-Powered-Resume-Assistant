# RAG-Resume: Retrieval-Augmented Resume ↔ Job-Description Analyst

A lean, end-to-end RAG system that ingests resumes & job descriptions (PDF/DOCX/TXT), builds a vector index, retrieves the most relevant chunks, and generates grounded answers & gap analyses. Built with **Python**, **LangChain**, **FAISS**, **PyMuPDF**, and **OpenAI**; served via **Streamlit** or **Gradio**.

> Focus use-case: **Resume ↔ JD contextual alignment** (skills coverage, gaps, impact phrasing, recruiter-friendly bullets).  
> Also includes a generic **PDF Q&A** mode.

---

## ✨ Features

- **Robust ingestion**: PDF/DOCX/TXT → clean text → smart chunking (token/semantic) with overlap.
- **Pluggable embeddings**: OpenAI text-embedding models (default), easily swap to local.
- **Vector store**: FAISS (in-memory or disk-backed); optional HNSW index config.
- **Hybrid retrieval** (optional): dense + keyword (BM25) for recall on niche terms.
- **Reranking** (optional): cross-encoder reranker for precision on tricky queries.
- **Two apps**:
  - `apps/pdf_qa`: ask questions of any document set.
  - `apps/resume_jd`: compare Resume vs JD → coverage %, gaps, suggested bullets, and summary.
- **Evaluation**: RAGAS metrics (faithfulness, answer relevance, context precision/recall).
- **Config-first**: all knobs in `config.yaml`.
- **Production-ready scaffolding**: CLI, logging, tests, Dockerfile, Makefile.

---

## 🧱 Architecture (high-level)

```
          ┌─────────────┐
PDFs/DOCX →  Ingestion  ├───► Cleaning/Normalization ─┐
          └─────┬───────┘                              │
                ▼                                      │
        Chunking (token/semantic, overlap)             │
                ▼                                      │
     Embeddings (OpenAI or local)                      │
                ▼                                      │
        Vector Store (FAISS) ◄─── Persist/Load ────────┘
                │
        Retriever (k, filters) ──► (optional) Reranker
                │
          Prompt Composer (system + user + contexts)
                │
          LLM (OpenAI) → Grounded Answer / Alignment Report
```

---

## 🚀 Quickstart

### 1) Requirements
- Python **3.10+**
- macOS/Linux/Windows
- An OpenAI API key

### 2) Setup

```bash
git clone <your-repo-url> rag-resume
cd rag-resume
python -m venv .venv && source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

Create `.env` (copy from `.env.example`):

```
OPENAI_API_KEY=sk-...
EMBEDDING_MODEL=text-embedding-3-small
CHAT_MODEL=gpt-4o-mini
```

*(Models are easy to change in `config.yaml`.)*

### 3) Ingest Documents

Put files in `data/`:

```
data/
  resumes/your_resume.pdf
  jds/target_job.pdf
  knowledge_base/  # any extra PDFs/notes
```

Run ingestion (build FAISS index):

```bash
python -m rag_resume.ingest   --src data/resumes data/jds data/knowledge_base   --chunk 800 --overlap 120 --splitter token   --persist .vectorstore/faiss_idx
```

> You can rerun ingestion safely—existing indexes will be updated or rebuilt.

### 4) Run an App

**Resume ↔ JD Alignment (Streamlit):**
```bash
streamlit run apps/resume_jd/app.py
```

**Generic PDF Q&A (Gradio):**
```bash
python apps/pdf_qa/app.py
```

---

## 🧩 Project Structure

```
rag-resume/
├─ apps/
│  ├─ pdf_qa/
│  │  └─ app.py
│  └─ resume_jd/
│     └─ app.py
├─ rag_resume/
│  ├─ ingest.py          # CLI: load → clean → chunk → embed → index
│  ├─ loaders.py         # PDF/DOCX/TXT loaders (PyMuPDF/docx)
│  ├─ splitters.py       # token/semantic splitters w/ overlap
│  ├─ embeddings.py      # OpenAI or local models
│  ├─ store.py           # FAISS persistence, HNSW params
│  ├─ retrieve.py        # retriever configs (k, filters), optional BM25
│  ├─ rerank.py          # optional cross-encoder reranker
│  ├─ prompts.py         # system & user prompt templates
│  ├─ chains.py          # LCEL chains: retrieval → compose → generate
│  ├─ align.py           # resume↔JD analysis logic & scoring
│  └─ utils.py           # logging, I/O, timing
├─ eval/
│  ├─ datasets/          # eval question sets, golden answers
│  ├─ ragas_eval.py      # run RAGAS metrics on a dataset
│  └─ reports/
├─ data/                 # your documents
├─ .env.example
├─ config.yaml
├─ requirements.txt
├─ Makefile
└─ Dockerfile
```

---

## ⚙️ Configuration (`config.yaml`)

```yaml
app:
  mode: resume_jd  # or pdf_qa
  top_k: 6
  rerank: false
  rerank_top_k: 4

models:
  embed: ${EMBEDDING_MODEL:-text-embedding-3-small}
  chat:  ${CHAT_MODEL:-gpt-4o-mini}

chunking:
  strategy: token      # token | semantic
  size: 800
  overlap: 120

store:
  type: faiss
  path: .vectorstore/faiss_idx
  faiss:
    use_hnsw: true
    ef_search: 64
    m: 32

retrieval:
  hybrid: false        # dense + BM25
  bm25_weight: 0.25

prompts:
  style: concise       # concise | explanatory | executive

guardrails:
  max_context_tokens: 6000
  answer_citations: true
```

---

## 🧪 Using the CLI

### Ingest
```bash
python -m rag_resume.ingest   --src data/resumes data/jds   --chunk 800 --overlap 120 --splitter token   --persist .vectorstore/faiss_idx
```

### Dry-run (view stats only)
```bash
python -m rag_resume.ingest --src data/jds --dry_run
```

---

## 🧠 Prompting (core templates)

**System (excerpt):**
```
You are a resume–JD alignment assistant. Use ONLY the provided context chunks.
If information is missing, say so, and suggest how to obtain it. Cite chunk titles.
Return: (1) coverage summary, (2) missing skills/gaps, (3) 3–5 action bullets,
(4) recruiter-friendly summary (3 sentences).
```

**User (resume↔JD):**
```
Analyze alignment between the given resume and job description. Weight hands-on results (> tools),
prefer quantified impact, and flag vague claims. Propose improved bullet points with numbers.
```

---

## 📊 Resume ↔ JD Scoring (heuristics)

- **Coverage** (%): weighted match across skills/tech/stacks/responsibilities.
- **Depth**: evidence of hands-on vs. “familiar with”.
- **Impact**: presence of metrics (%, $, time saved, latency reduced).
- **Recency**: recent roles/skills weigh higher.
- **Relevance**: domain match (fintech, ads, growth, etc.).

Outputs:
- Coverage % and a heatmap table.
- Gaps + concrete bullet rewrites.
- Executive summary for recruiters.

---

## 🧪 Evaluation with RAGAS

Prepare a small eval set in `eval/datasets/`:

```json
[
  {
    "question": "What experiment frameworks does the JD require?",
    "contexts": ["...chunk text 1...", "...chunk text 2..."],
    "ground_truth": "A/B testing, uplift modeling, DoE"
  }
]
```

Run:

```bash
python eval/ragas_eval.py   --dataset eval/datasets/resume_jd_small.json   --index .vectorstore/faiss_idx   --report eval/reports/resume_jd_ragas.json
```

Metrics reported:
- **Faithfulness**
- **Answer Relevance**
- **Context Precision**
- **Context Recall**

---

## 🛡️ Privacy & Safety

- No documents are uploaded anywhere except your chosen embedding provider.
- Use local embeddings if required; redact PII in pre-processing (`loaders.py` supports simple regex rules).
- `.env` is git-ignored. Treat vectorstore like source of truth—don’t commit unless intended.

---

## 🐳 Docker (optional)

```bash
docker build -t rag-resume:latest .
docker run --env-file .env -p 8501:8501 -v $(pwd):/app rag-resume:latest
# Streamlit will be available on http://localhost:8501
```

---

## 🧰 Makefile (handy targets)

```makefile
install:
	pip install -r requirements.txt

ingest:
	python -m rag_resume.ingest --src data/resumes data/jds --persist .vectorstore/faiss_idx

run-pdfqa:
	python apps/pdf_qa/app.py

run-resumejd:
	streamlit run apps/resume_jd/app.py

eval:
	python eval/ragas_eval.py --dataset eval/datasets/resume_jd_small.json --index .vectorstore/faiss_idx
```

---

## 🧷 Troubleshooting

- **OOM / slow ingestion**: lower `chunking.size`, increase `overlap` modestly (80–120), or ingest fewer files per run.
- **Hallucinations**: ensure `answer_citations: true`, raise `top_k` slightly, enable reranker.
- **Low recall for rare terms**: enable `retrieval.hybrid: true` (BM25).
- **Index not found**: re-run ingest with `--persist` and verify path in `config.yaml`.

---

## 🗺️ Roadmap

- [ ] Add **document filters** (by source, date, section).
- [ ] **Section-aware** chunking (Experience, Skills, Education).
- [ ] **Skill taxonomy** expansion (ONET/ESCO mapping).
- [ ] **Auto-bullet quantification** (estimate impact ranges when numbers missing).
- [ ] **Batch scoring** for many JDs at once.
- [ ] **Export pack**: PDF report + tailored resume draft.

---

## 📄 License

MIT — do whatever you want; attribution appreciated.

---

## 🤝 Contributing

PRs welcome! Keep functions pure where practical, prefer typed signatures, and include a short test for new logic.
