import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from google import genai
except ImportError:
    genai = None


@dataclass
class RetrievedChunk:
    source: str
    text: str
    score: float


def load_knowledge_chunks(kb_dir: Path, chunk_size: int = 500, overlap: int = 80) -> list[dict]:
    if not kb_dir.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    chunks: list[dict] = []
    files = sorted(list(kb_dir.glob("*.md")) + list(kb_dir.glob("*.txt")))
    for path in files:
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            continue
        start = 0
        step = max(1, chunk_size - overlap)
        idx = 0
        while start < len(content):
            piece = content[start : start + chunk_size].strip()
            if piece:
                chunks.append(
                    {
                        "id": f"{path.name}#chunk{idx}",
                        "source": path.name,
                        "text": piece,
                    }
                )
                idx += 1
            start += step
    return chunks


class ComplianceTriageAgent:
    def __init__(
        self,
        router_path: Path,
        kb_dir: Path,
        embedding_model: str = "all-MiniLM-L6-v2",
        gemini_model: str = "gemini-3.5-flash-lite",
    ) -> None:
        if not router_path.exists():
            raise FileNotFoundError(f"Router model not found: {router_path}")
        self.router = joblib.load(router_path)
        self.embedder = SentenceTransformer(embedding_model)
        self.chunks = load_knowledge_chunks(kb_dir)
        self.gemini_model = gemini_model

        if self.chunks:
            texts = [c["text"] for c in self.chunks]
            emb = self.embedder.encode(texts, normalize_embeddings=True)
            self.chunk_embeddings = np.asarray(emb, dtype=np.float32)
        else:
            self.chunk_embeddings = np.empty((0, 384), dtype=np.float32)

        api_key = os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=api_key) if (genai and api_key) else None

    def route_complaint(self, text: str) -> dict:
        pred_product = str(self.router.predict([text])[0])
        result = {"predicted_product": pred_product}
        if hasattr(self.router, "decision_function"):
            scores = self.router.decision_function([text])[0]
            classes = list(self.router.classes_)
            ranked = sorted(
                zip(classes, [float(s) for s in scores]),
                key=lambda x: x[1],
                reverse=True,
            )
            result["decision_scores"] = ranked
        return result

    def retrieve_policy(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        if len(self.chunks) == 0:
            return []
        q_emb = self.embedder.encode([query], normalize_embeddings=True)[0].astype(np.float32)
        scores = self.chunk_embeddings @ q_emb
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievedChunk(
                source=self.chunks[i]["source"],
                text=self.chunks[i]["text"],
                score=float(scores[i]),
            )
            for i in top_indices
        ]

    def triage(self, complaint_text: str, top_k: int = 3) -> dict:
        routing = self.route_complaint(complaint_text)
        query = f"Product: {routing['predicted_product']}\nComplaint: {complaint_text[:1000]}"
        retrieved = self.retrieve_policy(query, top_k=top_k)

        context_block = "\n\n".join(
            f"[{r.source} | score={r.score:.3f}]\n{r.text}" for r in retrieved
        )

        if self.client is not None:
            prompt = (
                "You are a financial compliance triage assistant. "
                "Use ONLY the provided policy context to draft a concise triage summary and action checklist. "
                "If a detail is not in the context, state that it is not covered in the retrieved policy.\n\n"
                f"Predicted Product Queue: {routing['predicted_product']}\n"
                f"Complaint Narrative:\n{complaint_text[:1500]}\n\n"
                f"Retrieved Policy Context:\n{context_block}\n\n"
                "Return a concise response with:\n"
                "1. Triage Summary\n"
                "2. Key Risk / Escalation Flags\n"
                "3. Next Steps (grounded in policy context)"
            )
            response = self.client.models.generate_content(
                model=self.gemini_model,
                contents=prompt,
            )
            memo = response.text or ""
            mode = f"gemini:{self.gemini_model}"
        else:
            top_bullets = [r.text for r in retrieved]
            memo = (
                f"[Offline Rule/Context Mode - set GEMINI_API_KEY for LLM synthesis]\n"
                f"Routed Queue: {routing['predicted_product']}\n"
                f"Top Policy Guidance:\n" + "\n".join(top_bullets)
            )
            mode = "extractive_fallback"

        return {
            "routing": routing,
            "triage_mode": mode,
            "retrieved_chunks": [
                {"source": r.source, "score": round(r.score, 4), "text": r.text}
                for r in retrieved
            ],
            "triage_memo": memo,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run routing + RAG compliance triage on a complaint.")
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Consumer complaint narrative text",
    )
    parser.add_argument(
        "--router-model",
        type=Path,
        default=Path("models/router_tfidf_linsvc.joblib"),
    )
    parser.add_argument(
        "--kb-dir",
        type=Path,
        default=Path("data/knowledge_base"),
    )
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    agent = ComplianceTriageAgent(router_path=args.router_model, kb_dir=args.kb_dir)
    output = agent.triage(args.text, top_k=args.top_k)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()