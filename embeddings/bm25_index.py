import json
import pickle
import logging
import re
from pathlib import Path
from rank_bm25 import BM25Okapi


INPUT_PATH   = Path("ner/entities_per_chunk.json")
INDEX_PATH   = Path("embeddings/bm25_index.pkl")
CORPUS_PATH  = Path("embeddings/bm25_corpus.json")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "this", "that", "these", "those",
    "it", "its", "as", "not", "no", "nor", "so", "yet", "both", "either",
    "each", "than", "too", "very", "just", "also", "however", "therefore",
}


def tokenise(text: str) -> list[str]:
    """
    Simple tokeniser for BM25:
      1. Lowercase
      2. Split on non-alphanumeric characters (keeps hyphenated terms split)
      3. Remove stopwords and tokens shorter than 2 characters
    """
    text   = text.lower()
    tokens = re.split(r"[^a-z0-9]+", text)
    tokens = [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
    return tokens


def build_index(chunks: list[dict]):
    log.info("Tokenising %d chunks...", len(chunks))

    tokenised_corpus = []
    corpus_meta      = []   

    for chunk in chunks:
        tokens = tokenise(chunk["text"])
        tokenised_corpus.append(tokens)
        corpus_meta.append({
            "chunk_id":  chunk.get("chunk_id", ""),
            "doc_id":    chunk.get("doc_id", ""),
            "pubmed_id": chunk.get("pubmed_id", ""),
            "title":     chunk.get("title", ""),
            "text":      chunk["text"],
            "drugs":     chunk.get("drugs", []),
            "pathogens": chunk.get("pathogens", []),
            "genes":     chunk.get("genes", []),
        })

    log.info("Building BM25 index...")
    bm25 = BM25Okapi(tokenised_corpus)

   
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(INDEX_PATH, "wb") as f:
        pickle.dump(bm25, f)
    log.info("Saved BM25 index → %s", INDEX_PATH)

    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(corpus_meta, f, indent=2, ensure_ascii=False)
    log.info("Saved corpus metadata → %s", CORPUS_PATH)


    log.info("── Sanity check: query = 'klebsiella carbapenem resistance' ──")
    test_query  = tokenise("klebsiella carbapenem resistance")
    scores      = bm25.get_scores(test_query)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]

    for rank, idx in enumerate(top_indices, 1):
        log.info("  Rank %d | score=%.2f | %s", rank, scores[idx],
                 corpus_meta[idx]["text"][:100])

    log.info("── BM25 Index Summary ────────────────────────────────")
    log.info("  Documents indexed : %d", len(tokenised_corpus))
    avg_tokens = sum(len(t) for t in tokenised_corpus) / max(len(tokenised_corpus), 1)
    log.info("  Avg tokens/chunk  : %.0f", avg_tokens)
    log.info("✅  BM25 index ready")


def main():
    if not INPUT_PATH.exists():
        log.error("Input not found: %s  →  run normalize_entities.py first", INPUT_PATH)
        return

    with open(INPUT_PATH, encoding="utf-8") as f:
        chunks: list[dict] = json.load(f)
    log.info("Loaded %d chunks", len(chunks))

    build_index(chunks)


if __name__ == "__main__":
    main()