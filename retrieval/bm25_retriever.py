
import json
import pickle
import logging
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))  

from retrieval.dense_retriever import RetrievedChunk   


BM25_INDEX_PATH  = Path("embeddings/bm25_index.pkl")
BM25_CORPUS_PATH = Path("embeddings/bm25_corpus.json")
DEFAULT_TOP_K    = 5

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

STOPWORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","are","was","were","be","been","have","has","had",
    "do","does","did","will","would","could","should","this","that","it",
    "as","not","no","so","each","than","too","very","just","also",
}


def tokenise(text: str) -> list[str]:
    text   = text.lower()
    tokens = re.split(r"[^a-z0-9]+", text)
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


class BM25Retriever:
   

    def __init__(self, top_k: int = DEFAULT_TOP_K):
        self.top_k = top_k
        self._load()

    def _load(self):
        log.info("Loading BM25Retriever...")

        if not BM25_INDEX_PATH.exists():
            raise FileNotFoundError(
                f"BM25 index not found: {BM25_INDEX_PATH}\n"
                
            )

        with open(BM25_INDEX_PATH, "rb") as f:
            self.bm25 = pickle.load(f)

        with open(BM25_CORPUS_PATH, encoding="utf-8") as f:
            self.corpus: list[dict] = json.load(f)

        log.info("BM25Retriever ready. Corpus size: %d chunks.", len(self.corpus))

    def retrieve(self, question: str, top_k: int = None) -> list[RetrievedChunk]:
        
        k      = top_k or self.top_k
        tokens = tokenise(question)

        if not tokens:
            log.warning("Question tokenised to empty list — returning no results.")
            return []

        scores     = self.bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

     
        max_score = scores[top_indices[0]] if top_indices else 1.0
        max_score = max(max_score, 1e-6)   

        chunks = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue                   # skip zero-score results

            meta = self.corpus[idx]
            chunks.append(RetrievedChunk(
                chunk_id  = meta.get("chunk_id",  ""),
                doc_id    = meta.get("doc_id",    ""),
                pubmed_id = meta.get("pubmed_id", ""),
                title     = meta.get("title",     ""),
                text      = meta.get("text",      ""),
                score     = round(scores[idx] / max_score, 4),   # normalised
                source    = "bm25",
                drugs     = meta.get("drugs",     []),
                pathogens = meta.get("pathogens", []),
                genes     = meta.get("genes",     []),
            ))

        return chunks


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    retriever = BM25Retriever(top_k=5)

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
            print(f"  [{i}] score={r.score:.4f} | {r.title[:60]}")
            print(f"      {r.text[:150]}...")