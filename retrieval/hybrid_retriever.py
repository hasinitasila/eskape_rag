

import logging
from dataclasses import dataclass, field
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval.dense_retriever import DenseRetriever, RetrievedChunk
from retrieval.bm25_retriever  import BM25Retriever

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

RRF_K     = 60     
DEFAULT_K = 5      


class HybridRetriever:
   

    def __init__(self, top_k: int = DEFAULT_K, fetch_k: int = 10):
       
        self.top_k   = top_k
        self.fetch_k = fetch_k
        self.dense   = DenseRetriever(top_k=fetch_k)
        self.bm25    = BM25Retriever(top_k=fetch_k)
        log.info("HybridRetriever ready (fetch_k=%d, top_k=%d)", fetch_k, top_k)

    def retrieve(self, question: str, top_k: int = None) -> list[RetrievedChunk]:
        
        k = top_k or self.top_k

        # ── Fetch from both retrievers ────────────────────────────────────────
        dense_results = self.dense.retrieve(question, top_k=self.fetch_k)
        bm25_results  = self.bm25.retrieve(question,  top_k=self.fetch_k)

        log.debug("Dense returned %d, BM25 returned %d chunks",
                  len(dense_results), len(bm25_results))

        # ── Reciprocal Rank Fusion ────────────────────────────────────────────
        rrf_scores: dict[str, float] = {}   # chunk_id → accumulated RRF score
        chunk_store: dict[str, RetrievedChunk] = {}  # chunk_id → chunk object

        for ranked_list in (dense_results, bm25_results):
            for rank, chunk in enumerate(ranked_list, start=1):
                cid = chunk.chunk_id or chunk.text[:50]   # fallback key if no id
                rrf_scores[cid]  = rrf_scores.get(cid, 0.0) + 1.0 / (rank + RRF_K)
                chunk_store[cid] = chunk                  # keep latest version

        # ── Sort by RRF score, take top-K ────────────────────────────────────
        sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:k]

        final = []
        for cid in sorted_ids:
            chunk         = chunk_store[cid]
            chunk.score   = round(rrf_scores[cid], 6)
            chunk.source  = "hybrid"
            final.append(chunk)

        return final

    def retrieve_with_breakdown(self, question: str) -> dict:
       
        dense_results  = self.dense.retrieve(question, top_k=self.fetch_k)
        bm25_results   = self.bm25.retrieve(question,  top_k=self.fetch_k)
        hybrid_results = self.retrieve(question)

        return {
            "question": question,
            "dense":    dense_results,
            "bm25":     bm25_results,
            "hybrid":   hybrid_results,
        }


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    retriever = HybridRetriever(top_k=5, fetch_k=10)

    test_questions = [
        "What resistance mechanisms does Pseudomonas aeruginosa use against fluoroquinolones?",
        "Which drugs work against carbapenem-resistant Klebsiella pneumoniae?",
        "What is the role of KPC enzymes in antibiotic resistance?",
    ]

    for question in test_questions:
        print(f"\n{'='*70}")
        print(f"Q: {question}")
        print(f"{'='*70}")
        results = retriever.retrieve(question)
        for i, r in enumerate(results, 1):
            print(f"  [{i}] rrf_score={r.score:.6f} | source={r.source}")
            print(f"      title: {r.title[:65]}")
            print(f"      text:  {r.text[:160]}...")
            if r.drugs:     print(f"      drugs:     {r.drugs[:3]}")
            if r.pathogens: print(f"      pathogens: {r.pathogens[:3]}")
        print()