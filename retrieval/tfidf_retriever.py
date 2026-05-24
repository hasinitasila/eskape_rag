

import sys
import json
import pickle
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from retrieval.dense_retriever import RetrievedChunk


INPUT_PATH    = Path("ner/entities_per_chunk.json")
INDEX_PATH    = Path("embeddings/tfidf_index.pkl")
MATRIX_PATH   = Path("embeddings/tfidf_matrix.pkl")
CORPUS_PATH   = Path("embeddings/tfidf_corpus.json")
DEFAULT_TOP_K = 5

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)




def build_tfidf_index():
    
    from sklearn.feature_extraction.text import TfidfVectorizer

    if not INPUT_PATH.exists():
        log.error("Input not found: %s — run normalize_entities.py first", INPUT_PATH)
        return

    with open(INPUT_PATH, encoding="utf-8", errors="ignore") as f:
        chunks = json.load(f)
    log.info("Loaded %d chunks", len(chunks))

    
    texts  = [c["text"] for c in chunks]
    corpus = [
        {
            "chunk_id":  c.get("chunk_id",  ""),
            "doc_id":    c.get("doc_id",    ""),
            "pubmed_id": c.get("pubmed_id", ""),
            "title":     c.get("title",     ""),
            "text":      c["text"],
            "drugs":     c.get("drugs",     []),
            "pathogens": c.get("pathogens", []),
            "genes":     c.get("genes",     []),
        }
        for c in chunks
    ]

    # Fit TF-IDF vectorizer
    # sublinear_tf: use log(tf) instead of raw tf — reduces impact of very frequent terms
    # min_df=2: ignore terms appearing in only 1 chunk (likely typos)
    # max_df=0.95: ignore terms in >95% of chunks (too common to be useful)
    # ngram_range=(1,2): use both single words and bigrams ("antibiotic resistance" as one feature)
    log.info("Fitting TF-IDF vectorizer (this takes ~30 seconds)...")
    vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
        ngram_range=(1, 2),       # unigrams + bigrams
        analyzer="word",
        stop_words="english",     # remove English stopwords
        max_features=50000,       # cap vocabulary size
    )

    tfidf_matrix = vectorizer.fit_transform(texts)
    log.info("TF-IDF matrix shape: %d chunks × %d features",
             tfidf_matrix.shape[0], tfidf_matrix.shape[1])

   
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(INDEX_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    log.info("Saved vectorizer → %s", INDEX_PATH)

    with open(MATRIX_PATH, "wb") as f:
        pickle.dump(tfidf_matrix, f)
    log.info("Saved TF-IDF matrix → %s", MATRIX_PATH)

    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2, ensure_ascii=False)
    log.info("Saved corpus metadata → %s", CORPUS_PATH)

    # Sanity check
    log.info("── Sanity check: 'klebsiella carbapenem resistance' ──")
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    q_vec  = vectorizer.transform(["klebsiella carbapenem resistance"])
    scores = cosine_similarity(q_vec, tfidf_matrix).flatten()
    top3   = np.argsort(scores)[::-1][:3]
    for rank, idx in enumerate(top3, 1):
        log.info("  Rank %d | score=%.4f | %s",
                 rank, scores[idx], corpus[idx]["text"][:100])

    log.info("TF-IDF index ready")


# ── Retriever class ───────────────────────────────────────────────────────────

class TFIDFRetriever:
    """
    TF-IDF based retriever.
    Loads pre-built index and answers queries via cosine similarity.
    """

    def __init__(self, top_k: int = DEFAULT_TOP_K):
        self.top_k = top_k
        self._load()

    def _load(self):
        for path in (INDEX_PATH, MATRIX_PATH, CORPUS_PATH):
            if not path.exists():
                raise FileNotFoundError(
                    f"TF-IDF index not found: {path}\n"
                    
                )

        log.info("Loading TFIDFRetriever...")
        with open(INDEX_PATH, "rb") as f:
            self.vectorizer = pickle.load(f)
        with open(MATRIX_PATH, "rb") as f:
            self.tfidf_matrix = pickle.load(f)
        with open(CORPUS_PATH, encoding="utf-8") as f:
            self.corpus: list[dict] = json.load(f)

        log.info("TFIDFRetriever ready. Corpus: %d chunks, Vocab: %d terms",
                 len(self.corpus), len(self.vectorizer.vocabulary_))

    def retrieve(self, question: str, top_k: int = None) -> list[RetrievedChunk]:
        
        import numpy as np
        from sklearn.metrics.pairwise import cosine_similarity

        k = top_k or self.top_k

       
        q_vec  = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()

        
        top_indices = np.argsort(scores)[::-1][:k]

        chunks = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            meta = self.corpus[idx]
            chunks.append(RetrievedChunk(
                chunk_id  = meta.get("chunk_id",  ""),
                doc_id    = meta.get("doc_id",    ""),
                pubmed_id = meta.get("pubmed_id", ""),
                title     = meta.get("title",     ""),
                text      = meta.get("text",      ""),
                score     = round(float(scores[idx]), 4),
                source    = "tfidf",
                drugs     = meta.get("drugs",     []),
                pathogens = meta.get("pathogens", []),
                genes     = meta.get("genes",     []),
            ))

        return chunks


if __name__ == "__main__":
    import sys
    if "--build" in sys.argv or True:   
        build_tfidf_index()

    
    log.info("Testing retrieval...")
    retriever = TFIDFRetriever(top_k=5)

    test_questions = [
        "Which drugs work against carbapenem-resistant Klebsiella pneumoniae?",
        "What resistance mechanisms does Pseudomonas aeruginosa use against fluoroquinolones?",
        "How does KPC enzyme confer carbapenem resistance?",
    ]
    for q in test_questions:
        print(f"\nQ: {q}")
        results = retriever.retrieve(q)
        for i, r in enumerate(results, 1):
            print(f"  [{i}] score={r.score:.4f} | {r.title[:60]}")
            print(f"      {r.text[:120]}...")