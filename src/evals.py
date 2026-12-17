import argparse
import json
from pathlib import Path
import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

try:
    from src.rag_agent import ComplianceTriageAgent
except ImportError:
    from rag_agent import ComplianceTriageAgent

MAX_LLM_JUDGE_ITEMS = 10


def load_holdout_split(
    sample_file: Path,
    seed: int,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, int]:
    """Load the cleaned complaint dataset and return a stratified holdout split."""
    if not sample_file.exists():
        raise FileNotFoundError(f"Sample file not found: {sample_file}")

    df = pd.read_parquet(sample_file)
    df = df.dropna(subset=["text", "product"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["product"] = df["product"].astype(str).str.strip()
    df = df[(df["text"] != "") & (df["product"] != "")].reset_index(drop=True)

    if len(df) < 2:
        raise ValueError(f"Not enough valid rows to split in {sample_file} (found {len(df)})")

    _, X_test, _, y_test = train_test_split(
        df["text"],
        df["product"],
        test_size=test_size,
        random_state=seed,
        stratify=df["product"],
    )
    test_df = pd.DataFrame({"text": X_test, "product": y_test})
    return test_df, len(df)


def evaluate_routing(agent: ComplianceTriageAgent, test_df: pd.DataFrame) -> dict:
    """Evaluate the baseline TF-IDF + LinearSVC router on the full holdout split."""
    y_true = test_df["product"].tolist()
    y_pred = [str(p) for p in agent.router.predict(test_df["text"].tolist())]
    labels = sorted(set(y_true) | set(y_pred))

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    per_class = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    return {
        "holdout_rows": len(test_df),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": {
            label: {
                "precision": round(float(per_class[label]["precision"]), 4),
                "recall": round(float(per_class[label]["recall"]), 4),
                "f1_score": round(float(per_class[label]["f1-score"]), 4),
                "support": int(per_class[label]["support"]),
            }
            for label in labels
        },
    }


def extract_content_words(text: str) -> list[str]:
    """Tokenize lowercase alphanumeric words excluding English stopwords and 1-char tokens."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [tok for tok in tokens if len(tok) > 1 and tok not in ENGLISH_STOP_WORDS]


def compute_grounding_overlap(
    memo: str,
    complaint_text: str,
    retrieved_chunks: list[dict],
) -> float:
    """Compute fraction of memo content words grounded in retrieved chunks or complaint text."""
    memo_words = extract_content_words(memo)
    if not memo_words:
        return 0.0

    reference_text = " ".join(
        [complaint_text] + [str(chunk.get("text", "")) for chunk in retrieved_chunks]
    )
    reference_vocab = set(extract_content_words(reference_text))
    if not reference_vocab:
        return 0.0

    grounded_count = sum(1 for word in memo_words if word in reference_vocab)
    return grounded_count / len(memo_words)


def _parse_judge_response(raw_text: str) -> tuple[int | None, str]:
    """Parse a 1-5 groundedness score and rationale from an LLM judge response."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()

    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict) and "score" in payload:
            score = int(payload["score"])
            if 1 <= score <= 5:
                return score, str(payload.get("reason", "")).strip()
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    match = re.search(r"\b([1-5])\b", cleaned)
    if match:
        return int(match.group(1)), cleaned[:300]
    return None, cleaned[:300]


def judge_groundedness_with_llm(
    agent: ComplianceTriageAgent,
    complaint_text: str,
    predicted_product: str,
    retrieved_chunks: list[dict],
    memo: str,
) -> dict:
    """Use agent.client to score memo groundedness/faithfulness from 1 to 5."""
    context_block = "\n\n".join(
        f"[{c.get('source', 'unknown')} | score={c.get('score', 0.0)}]\n{c.get('text', '')}"
        for c in retrieved_chunks
    )
    prompt = (
        "You are an impartial compliance evaluation judge. "
        "Rate how grounded and faithful the Triage Memo is to ONLY the Complaint Narrative "
        "and Retrieved Policy Context on a 1-5 integer scale:\n"
        "1 = Mostly unsupported or contradicts context\n"
        "2 = Multiple unsupported claims\n"
        "3 = Partially grounded with some unverified details\n"
        "4 = Mostly grounded with minor phrasing gaps\n"
        "5 = Completely grounded and faithful to the provided context\n\n"
        f"Predicted Queue: {predicted_product}\n"
        f"Complaint Narrative:\n{complaint_text[:1500]}\n\n"
        f"Retrieved Policy Context:\n{context_block}\n\n"
        f"Triage Memo:\n{memo[:2000]}\n\n"
        'Respond strictly with JSON: {"score": <int 1-5>, "reason": "<brief 1-sentence reason>"}'
    )
    try:
        response = agent.client.models.generate_content(
            model=agent.gemini_model,
            contents=prompt,
        )
        raw_text = response.text or ""
        score, reason = _parse_judge_response(raw_text)
        return {"score": score, "reason": reason, "error": None if score is not None else "Unparseable score"}
    except Exception as exc:  # noqa: BLE001
        return {"score": None, "reason": "", "error": str(exc)}


def evaluate_triage_slice(
    agent: ComplianceTriageAgent,
    test_df: pd.DataFrame,
    n_samples: int,
    top_k: int,
    seed: int,
    use_llm_judge: bool,
) -> tuple[dict, dict, list[dict]]:
    """Run ComplianceTriageAgent on a sampled holdout slice and compute triage/grounding metrics."""
    actual_n = min(max(0, n_samples), len(test_df))
    if actual_n == 0:
        empty_slice = {
            "n_evaluated": 0,
            "triage_modes": [],
            "routing_accuracy": 0.0,
            "avg_top_chunk_score": 0.0,
            "non_empty_memo_rate": 0.0,
            "avg_grounding_overlap_ratio": 0.0,
        }
        judge_summary = {
            "enabled": use_llm_judge,
            "status": "skipped_no_samples" if use_llm_judge else "disabled",
            "n_judged": 0,
            "avg_groundedness_score": None,
        }
        return empty_slice, judge_summary, []

    sampled_df = test_df.sample(n=actual_n, random_state=seed)
    records: list[dict] = []
    judge_inputs: list[tuple[int, str, str, list[dict], str]] = []

    for row_idx, row in sampled_df.iterrows():
        complaint_text = str(row["text"])
        true_product = str(row["product"])
        triage_out = agent.triage(complaint_text, top_k=top_k)

        predicted_product = str(triage_out["routing"]["predicted_product"])
        routing_correct = predicted_product == true_product
        retrieved = triage_out.get("retrieved_chunks", [])
        top_score = float(retrieved[0]["score"]) if retrieved else 0.0
        top_source = str(retrieved[0]["source"]) if retrieved else None
        memo = str(triage_out.get("triage_memo", ""))
        memo_non_empty = len(memo.strip()) > 0
        overlap_ratio = compute_grounding_overlap(memo, complaint_text, retrieved)
        mode = str(triage_out.get("triage_mode", "unknown"))

        record_idx = len(records)
        records.append(
            {
                "row_index": int(row_idx),
                "true_product": true_product,
                "predicted_product": predicted_product,
                "routing_correct": routing_correct,
                "triage_mode": mode,
                "top_chunk_source": top_source,
                "top_chunk_score": round(top_score, 4),
                "memo_non_empty": memo_non_empty,
                "memo_length_chars": len(memo),
                "grounding_overlap_ratio": round(overlap_ratio, 4),
                "text_preview": complaint_text[:180],
            }
        )
        if len(judge_inputs) < MAX_LLM_JUDGE_ITEMS:
            judge_inputs.append((record_idx, complaint_text, predicted_product, retrieved, memo))

    slice_summary = {
        "n_evaluated": len(records),
        "triage_modes": sorted({r["triage_mode"] for r in records}),
        "routing_accuracy": round(sum(1 for r in records if r["routing_correct"]) / len(records), 4),
        "avg_top_chunk_score": round(sum(r["top_chunk_score"] for r in records) / len(records), 4),
        "non_empty_memo_rate": round(sum(1 for r in records if r["memo_non_empty"]) / len(records), 4),
        "avg_grounding_overlap_ratio": round(
            sum(r["grounding_overlap_ratio"] for r in records) / len(records), 4
        ),
    }

    if not use_llm_judge:
        judge_summary = {
            "enabled": False,
            "status": "disabled",
            "n_judged": 0,
            "avg_groundedness_score": None,
        }
    elif agent.client is None:
        print(
            "Warning: --llm-judge requested, but GEMINI_API_KEY / google-genai client is unavailable. Skipping LLM judge.",
            file=sys.stderr,
        )
        judge_summary = {
            "enabled": True,
            "status": "skipped_no_client",
            "n_judged": 0,
            "avg_groundedness_score": None,
        }
    else:
        valid_scores: list[int] = []
        errors: list[str] = []
        for record_idx, complaint_text, predicted_product, retrieved, memo in judge_inputs:
            verdict = judge_groundedness_with_llm(
                agent=agent,
                complaint_text=complaint_text,
                predicted_product=predicted_product,
                retrieved_chunks=retrieved,
                memo=memo,
            )
            records[record_idx]["llm_judge_score"] = verdict["score"]
            records[record_idx]["llm_judge_reason"] = verdict["reason"]
            if verdict["score"] is not None:
                valid_scores.append(verdict["score"])
            elif verdict["error"]:
                errors.append(verdict["error"])

        judge_summary = {
            "enabled": True,
            "status": "completed" if valid_scores else "failed",
            "model": agent.gemini_model,
            "n_attempted": len(judge_inputs),
            "n_judged": len(valid_scores),
            "avg_groundedness_score": round(sum(valid_scores) / len(valid_scores), 4)
            if valid_scores
            else None,
            "errors": errors[:5],
        }

    return slice_summary, judge_summary, records


def print_summary(report: dict, report_out: Path) -> None:
    """Print a concise human-readable evaluation summary to stdout."""
    cfg = report["config"]
    routing = report["routing_holdout"]
    triage = report["triage_slice"]
    judge = report["llm_judge"]

    print("=== CFPB Complaint Router & Compliance Triage Evaluation ===")
    print(
        f"Dataset: {cfg['sample_file']} (total={cfg['total_rows']}, "
        f"holdout={routing['holdout_rows']}, seed={cfg['seed']})"
    )
    print(f"Router:  {cfg['router_model']} | KB: {cfg['kb_dir']} | top_k={cfg['top_k']}")
    print("\n[Holdout Routing Evaluation]")
    print(f"  Accuracy:    {routing['accuracy']:.4f}")
    print(f"  Macro F1:    {routing['macro_f1']:.4f}")
    print(f"  Weighted F1: {routing['weighted_f1']:.4f}")

    print(f"\n[Compliance Triage Slice (n={triage['n_evaluated']}, mode={', '.join(triage['triage_modes'])})]")
    print(f"  Slice Routing Accuracy:       {triage['routing_accuracy']:.4f}")
    print(f"  Avg Top Chunk Similarity:     {triage['avg_top_chunk_score']:.4f}")
    print(f"  Non-Empty Memo Rate:          {triage['non_empty_memo_rate']:.4f}")
    print(f"  Avg Grounding Overlap Ratio:  {triage['avg_grounding_overlap_ratio']:.4f}")

    if judge["enabled"]:
        print("\n[LLM Judge Groundedness (1-5)]")
        print(f"  Status: {judge['status']} | Judged: {judge['n_judged']}")
        if judge["avg_groundedness_score"] is not None:
            print(f"  Avg Groundedness Score: {judge['avg_groundedness_score']:.2f} / 5.00")

    print(f"\nSaved JSON report to: {report_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate complaint routing and RAG compliance triage."
    )
    parser.add_argument(
        "--sample-file",
        type=Path,
        default=Path("data/raw/complaints_sample.parquet"),
        help="Path to cleaned complaint Parquet dataset",
    )
    parser.add_argument(
        "--router-model",
        type=Path,
        default=Path("models/router_tfidf_linsvc.joblib"),
        help="Path to serialized TF-IDF + LinearSVC router",
    )
    parser.add_argument(
        "--kb-dir",
        type=Path,
        default=Path("data/knowledge_base"),
        help="Path to compliance knowledge base directory",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=20,
        help="Number of holdout complaints to run through full RAG triage",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of knowledge base chunks to retrieve per complaint",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for holdout split and triage slice sampling",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=Path("eval_results.json"),
        help="Output path for the JSON evaluation report",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Optionally score groundedness (1-5) on up to 10 items using Gemini when GEMINI_API_KEY is set",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    test_df, total_rows = load_holdout_split(args.sample_file, seed=args.seed, test_size=0.2)

    agent = ComplianceTriageAgent(
        router_path=args.router_model,
        kb_dir=args.kb_dir,
    )

    routing_metrics = evaluate_routing(agent, test_df)
    slice_metrics, judge_metrics, sample_records = evaluate_triage_slice(
        agent=agent,
        test_df=test_df,
        n_samples=args.n_samples,
        top_k=args.top_k,
        seed=args.seed,
        use_llm_judge=args.llm_judge,
    )

    report = {
        "config": {
            "sample_file": str(args.sample_file),
            "router_model": str(args.router_model),
            "kb_dir": str(args.kb_dir),
            "total_rows": total_rows,
            "test_size": 0.2,
            "n_samples": args.n_samples,
            "top_k": args.top_k,
            "seed": args.seed,
            "llm_judge_requested": args.llm_judge,
        },
        "routing_holdout": routing_metrics,
        "triage_slice": slice_metrics,
        "llm_judge": judge_metrics,
        "samples": sample_records,
    }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_summary(report, args.report_out)


if __name__ == "__main__":
    main()
