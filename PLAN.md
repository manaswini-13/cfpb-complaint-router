# Consumer Complaint Router — Project Plan

Minimal, modular 4-stage pipeline built on the CFPB Consumer Complaint Database Search API (`https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/`).

## Repository Layout

```text
cfpb-complaint-router/
├── PLAN.md
├── data/
│   ├── raw/          # Raw ingested complaint Parquet files
│   ├── processed/    # Train/val/test splits and labeled artifacts
│   └── index/        # Vector / lexical index for compliance RAG
├── models/           # Serialized baseline router artifacts
├── eval/             # Evaluation reports and benchmark metrics
└── src/
    ├── ingest.py     # Stage 1: CFPB API ingestion
    ├── train_router.py   # Stage 2: TF-IDF + LinearSVC routing baseline
    ├── triage_agent.py   # Stage 3: RAG + compliance triage agent
    └── evaluate.py       # Stage 4: Routing + RAG/agent evaluation harness
```

---

## Stage 1: API Data Ingestion (`src/ingest.py`)

**Goal:** Fetch real consumer complaint narratives and routing labels from the CFPB Search API into a clean, reproducible local dataset.

- **Inputs:**
  - CLI args: `--limit` (default `5000`), `--output` (default `data/raw/complaints_sample.parquet`), optional `--date-received-min` (`YYYY-MM-DD`).
  - Remote endpoint: CFPB Search API (`has_narrative=yes`, `format=json`, `size`, `frm` pagination).
- **Processing:**
  - Paginate with retry/backoff and request timeouts until `--limit` valid records are gathered (or API results exhaust).
  - Extract `complaint_id`, `product`, `sub_product`, `issue`, `sub_issue`, `company`, `date_received`, and `narrative` (`complaint_what_happened`).
  - Drop rows missing `product` or non-empty `narrative`.
- **Outputs:**
  - Parquet dataset at `--output` (default `data/raw/complaints_sample.parquet`).
  - Console summary: total valid row count and top `product` distribution.

---

## Stage 2: TF-IDF + LinearSVC Routing Baseline (`src/train_router.py`)

**Goal:** Train a fast, interpretable multi-class complaint router that maps complaint narratives to target `product` queues (and optionally `issue`).

- **Inputs:**
  - Raw Parquet dataset: `data/raw/complaints_sample.parquet`.
  - Configurable split/filter params (e.g., minimum class support threshold, test fraction, random seed).
- **Processing:**
  - Normalize rare product categories or filter classes below minimum support, then perform a stratified train/validation/test split.
  - Fit a scikit-learn `Pipeline` with `TfidfVectorizer` (unigrams + bigrams, sublinear TF) and `LinearSVC` (with optional `CalibratedClassifierCV` for confidence scores).
  - Support confidence thresholding so low-confidence complaints can be flagged for manual review or Stage 3 escalation.
- **Outputs:**
  - Stratified splits: `data/processed/train.parquet`, `data/processed/test.parquet`.
  - Serialized model artifact: `models/tfidf_linearsvc.joblib`.
  - Baseline holdout metrics summary (macro-F1, weighted-F1, accuracy, per-class precision/recall).

---

## Stage 3: RAG + Compliance Triage Agent (`src/triage_agent.py`)

**Goal:** Enrich routed complaints with relevant CFPB regulatory/policy context and structured compliance triage (severity, potential statutory triggers, escalation recommendation).

- **Inputs:**
  - Complaint narrative (CLI text or rows from `data/processed/test.parquet`) and Stage 2 predicted `product` + confidence score from `models/tfidf_linearsvc.joblib`.
  - Local compliance knowledge base (e.g., CFPB supervision/examination summaries, Regulation E/Z/F/V excerpts) indexed in `data/index/`.
- **Processing:**
  - Retrieve top-k relevant compliance passages for the complaint narrative and predicted product queue.
  - Prompt an LLM (or deterministic structured fallback) with the complaint text, routed queue, and retrieved citations to produce a JSON triage record:
    - `assigned_queue` (confirming or overriding baseline route)
    - `urgency` (`low` | `medium` | `high`)
    - `compliance_flags` (e.g., UDAAP, FDCPA, FCRA, Reg E, Reg Z indicators)
    - `citations` (retrieved source IDs/snippets)
    - `rationale` (concise evidence-backed summary)
- **Outputs:**
  - Structured triage JSONL file (e.g., `data/processed/triage_outputs.jsonl`) or single-complaint JSON output on stdout.

---

## Stage 4: Routing + RAG/Agent Evaluation Harness (`src/evaluate.py`)

**Goal:** Measure end-to-end routing accuracy, retrieval relevance, and triage output validity across a fixed test set.

- **Inputs:**
  - Ground-truth test set: `data/processed/test.parquet`.
  - Stage 2 model: `models/tfidf_linearsvc.joblib`.
  - Stage 3 triage outputs: `data/processed/triage_outputs.jsonl` (and gold/rubric labels where available).
- **Processing:**
  - **Routing evaluation:** Accuracy, macro-F1, weighted-F1, confusion matrix, and confidence-vs-accuracy calibration curve.
  - **RAG evaluation:** Context recall/hit-rate against expected regulatory domains and citation grounding check (verifying cited IDs exist in retrieved context).
  - **Agent triage evaluation:** JSON schema compliance rate, escalation precision/recall on high-urgency cases, and latency/token tracking.
- **Outputs:**
  - Machine-readable report: `eval/metrics.json`.
  - Human-readable summary table: `eval/report.md`.
