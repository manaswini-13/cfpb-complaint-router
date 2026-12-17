# CFPB Complaint Router & Compliance Triage Agent

A modular pipeline for routing Consumer Financial Protection Bureau (CFPB) complaint narratives to product queues and producing grounded compliance triage memos using retrieval-augmented generation (RAG).

## Project Overview

1. **Data Ingestion (`src/ingest.py`)**: Cleans and samples raw CFPB complaint CSV exports into a compact Parquet dataset with complaint narratives and product labels.
2. **Baseline Routing (`src/train_router.py`)**: Trains a fast, interpretable multi-class text classifier (`TfidfVectorizer` + balanced `LinearSVC`) to route complaints across five financial product queues.
3. **Compliance RAG Triage (`src/rag_agent.py`)**: Combines the trained router with semantic retrieval (`all-MiniLM-L6-v2`) over local compliance playbooks (`data/knowledge_base/`) and synthesizes a structured triage memo using Gemini (`gemini-3.5-flash-lite`) when `GEMINI_API_KEY` is set, or a deterministic extractive fallback offline.
4. **Evaluation Harness (`src/evals.py`)**: Measures holdout routing metrics (accuracy, macro-F1, weighted-F1), end-to-end RAG retrieval and memo grounding proxies, and optional LLM-as-a-judge faithfulness scoring.

## Repository Structure

```text
cfpb-complaint-router/
├── README.md
├── data/
│   ├── knowledge_base/          # Compliance triage playbooks (*.md)
│   │   ├── credit_card.md
│   │   ├── credit_reporting.md
│   │   ├── debt_collection.md
│   │   ├── mortgages_and_loans.md
│   │   └── retail_banking.md
│   └── raw/
│       ├── complaints.csv
│       └── complaints_sample.parquet
├── models/
│   └── router_tfidf_linsvc.joblib
└── src/
    ├── ingest.py                # Stage 1: CSV cleaning & sampling to Parquet
    ├── train_router.py          # Stage 2: TF-IDF + LinearSVC router training
    ├── rag_agent.py             # Stage 3: Routing + KB retrieval + triage agent
    └── evals.py                 # Stage 4: Routing & RAG grounding evaluation
```

## Setup (`.venv`)

Create and activate the virtual environment, then install dependencies:

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pandas pyarrow scikit-learn joblib numpy sentence-transformers google-genai
```

Optional: set `GEMINI_API_KEY` to enable Gemini memo synthesis and `--llm-judge` scoring (without it, `rag_agent.py` and `evals.py` run cleanly in `extractive_fallback` mode):

```powershell
$env:GEMINI_API_KEY = "your-api-key"
```

## Run Commands

All commands below assume the repository root (`cfpb-complaint-router/`) as the working directory.

### 1. Ingest & Sample Raw Data

```powershell
.\.venv\Scripts\python.exe src/ingest.py `
  --input data/raw/complaints.csv `
  --output data/raw/complaints_sample.parquet `
  --limit 5000 `
  --seed 42
```

### 2. Train Baseline Router

```powershell
.\.venv\Scripts\python.exe src/train_router.py `
  --input data/raw/complaints_sample.parquet `
  --model-out models/router_tfidf_linsvc.joblib `
  --test-size 0.2 `
  --seed 42
```

### 3. Run Compliance Triage Agent on a Single Complaint

```powershell
.\.venv\Scripts\python.exe src/rag_agent.py `
  --text "A debt collector keeps calling my workplace after I sent a written validation request and reported an unverified balance to the credit bureaus." `
  --router-model models/router_tfidf_linsvc.joblib `
  --kb-dir data/knowledge_base `
  --top-k 3
```

### 4. Evaluate Routing & RAG Triage

Run full holdout routing evaluation plus RAG triage evaluation on a sampled slice:

```powershell
.\.venv\Scripts\python.exe src/evals.py `
  --sample-file data/raw/complaints_sample.parquet `
  --router-model models/router_tfidf_linsvc.joblib `
  --kb-dir data/knowledge_base `
  --n-samples 20 `
  --top-k 3 `
  --seed 42 `
  --report-out eval_results.json
```

To also run optional LLM-as-a-judge groundedness scoring (1–5 scale, capped at 10 items, requires `GEMINI_API_KEY`):

```powershell
.\.venv\Scripts\python.exe src/evals.py --n-samples 20 --llm-judge --report-out eval_results.json
```

## Baseline Classifier Results

Evaluated on the stratified 20% holdout split (`1,000` test rows out of `5,000` sampled complaints, `seed=42`) using `models/router_tfidf_linsvc.joblib`:

| Metric | Score |
| --- | --- |
| Accuracy | **0.8230** |
| Macro-F1 | **0.7700** |
| Weighted-F1 | **0.8243** |

Sample class distribution across the 5,000-row dataset:
- `credit_reporting`: 2,849 (56.98%)
- `debt_collection`: 695 (13.90%)
- `mortgages_and_loans`: 552 (11.04%)
- `credit_card`: 475 (9.50%)
- `retail_banking`: 429 (8.58%)

## Key Engineering Tradeoffs

- **Macro-F1 vs. Accuracy under Class Imbalance**: Over half (56.98%) of the sampled complaints belong to `credit_reporting`, while minority queues such as `retail_banking` (8.58%) and `credit_card` (9.50%) represent critical regulatory workflows. Overall accuracy and weighted-F1 are dominated by the majority class, whereas **macro-F1** weights every product queue equally and surfaces degradation on smaller queues. Pairing `class_weight="balanced"` in `LinearSVC` with macro-F1 tracking prevents silent under-routing of smaller compliance categories.
- **Classical TF-IDF + LinearSVC Baseline Before RAG/LLM Triage**: Routing thousands of incoming complaints with TF-IDF unigrams/bigrams and a linear SVM executes in milliseconds at zero API cost, provides inspectable decision margins (`decision_function`), and establishes a strong `0.8230` accuracy / `0.7700` macro-F1 benchmark. Deferring LLM calls to Stage 3 (`ComplianceTriageAgent`) ensures expensive generative inference is used only for policy synthesis and escalation reasoning rather than basic queue assignment.
- **Grounding & Evaluation Considerations**:
  - **Deterministic, zero-cost grounding proxy**: `src/evals.py` computes a content-word overlap ratio (fraction of non-stopword memo tokens present in the retrieved KB chunks or complaint text) alongside non-empty memo rate and average top chunk cosine similarity. This catches gross hallucination or empty outputs without requiring external API calls, though high lexical overlap alone does not prove semantic faithfulness or logical correctness.
  - **Lightweight LLM judge**: The optional `--llm-judge` flag caps Gemini groundedness checks at 10 items to keep evaluation latency and token costs bounded while adding semantic faithfulness signal when `GEMINI_API_KEY` is configured.
  - **Offline resilience**: `ComplianceTriageAgent` falls back to `extractive_fallback` when no API key is present, allowing the full pipeline and evaluation harness to run reproducibly in offline or CI environments.
