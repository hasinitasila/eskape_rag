
import json
import pickle
import logging
import re
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

CHROMA_DIR      = Path("embeddings/chroma_store")
COLLECTION_NAME = "eskape_chunks"
BM25_INDEX_PATH = Path("embeddings/bm25_index.pkl")
BM25_CORPUS_PATH= Path("embeddings/bm25_corpus.json")
EMBED_MODEL     = "sentence-transformers/all-MiniLM-L6-v2"

TEST_QUERY = "Which drugs are effective against carbapenem-resistant Klebsiella pneumoniae?"


def test_chromadb():
    log.info("═══ ChromaDB Test ════════════════════════════════════")
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer

        client     = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = client.get_collection(COLLECTION_NAME)
        log.info("Collection '%s' contains %d chunks", COLLECTION_NAME, collection.count())

        model      = SentenceTransformer(EMBED_MODEL)
        q_vector   = model.encode([TEST_QUERY], convert_to_numpy=True).tolist()

        results = collection.query(query_embeddings=q_vector, n_results=3)

        log.info("Query: '%s'", TEST_QUERY)
        log.info("Top 3 semantic results:")
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ), 1):
            log.info("  [%d] score=%.4f | title: %s", i, 1 - dist, meta.get("title", "")[:60])
            log.info("      text: %s...", doc[:120])
        log.info("✅  ChromaDB OK")

    except Exception as e:
        log.error("ChromaDB test failed: %s", e)


def test_bm25():
    log.info("═══ BM25 Test ════════════════════════════════════════")
    try:
        STOPWORDS = {
            "a","an","the","and","or","in","on","to","for","of","with",
            "by","is","are","was","were","it","this","that","as","not",
        }
        def tokenise(text):
            tokens = re.split(r"[^a-z0-9]+", text.lower())
            return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]

        with open(BM25_INDEX_PATH, "rb") as f:
            bm25 = pickle.load(f)
        with open(BM25_CORPUS_PATH, encoding="utf-8") as f:
            corpus = json.load(f)

        tokens = tokenise(TEST_QUERY)
        scores = bm25.get_scores(tokens)
        top    = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]

        log.info("Query: '%s'", TEST_QUERY)
        log.info("Top 3 BM25 results:")
        for rank, idx in enumerate(top, 1):
            log.info("  [%d] score=%.4f | title: %s",
                     rank, scores[idx], corpus[idx]["title"][:60])
            log.info("      text: %s...", corpus[idx]["text"][:120])
        log.info("✅  BM25 OK")

    except Exception as e:
        log.error("BM25 test failed: %s", e)


def main():
    log.info("Test query: '%s'", TEST_QUERY)
    test_chromadb()
    test_bm25()
    log.info("═══ Verification complete ════════════════════════════")



if __name__ == "__main__":
    main()