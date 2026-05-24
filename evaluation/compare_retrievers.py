
import sys, json, re, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from retrieval.dense_retriever  import DenseRetriever
from retrieval.bm25_retriever   import BM25Retriever
from retrieval.tfidf_retriever  import TFIDFRetriever
from retrieval.hybrid_retriever import HybridRetriever

EVAL_DATASET_PATH = Path("evaluation/eval_dataset.json")
OUTPUT_PATH       = Path("evaluation/retriever_comparison.json")
TOP_K, EVAL_SUBSET = 5, 10

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

STOPWORDS = {"a","an","the","and","or","in","on","to","for","of","with","by",
             "is","are","was","were","it","this","that","as","not","be","been",
             "have","has","had","do","does","did","its","their"}

def content_words(text):
    return {t for t in re.split(r"\W+", text.lower())
            if len(t) > 3 and t not in STOPWORDS}

def chunk_relevance(chunk, gt, question):
    ref  = content_words(gt + " " + question)
    text = getattr(chunk, "text", "") or chunk.get("text", "")
    cw   = content_words(text)
    return round(len(cw & ref) / len(ref), 4) if ref else 0.0

def precision_at_k(chunks, gt, question, threshold=0.1):
    if not chunks: return 0.0
    return round(sum(1 for c in chunks
                     if chunk_relevance(c,gt,question) >= threshold) / len(chunks), 4)

def avg_relevance(chunks, gt, question):
    if not chunks: return 0.0
    return round(sum(chunk_relevance(c,gt,question) for c in chunks) / len(chunks), 4)

def compare_retrievers():
    if not EVAL_DATASET_PATH.exists():
        log.error("Eval dataset not found"); return

    with open(EVAL_DATASET_PATH, encoding="utf-8") as f:
        eval_data = json.load(f)[:EVAL_SUBSET]

    log.info("Loading all retrievers...")
    dense  = DenseRetriever(top_k=TOP_K)
    bm25   = BM25Retriever(top_k=TOP_K)
    tfidf  = TFIDFRetriever(top_k=TOP_K)
    hybrid = HybridRetriever(top_k=TOP_K, fetch_k=TOP_K*2)
    log.info("All retrievers loaded. Evaluating %d questions...", len(eval_data))

    results = []
    for i, item in enumerate(eval_data, 1):
        q, gt = item["question"], item["ground_truth"]
        log.info("[%d/%d] %s", i, len(eval_data), q[:60])

        dc = dense.retrieve(q)
        bc = bm25.retrieve(q)
        tc = tfidf.retrieve(q)
        hc = hybrid.retrieve(q)

        row = {
            "id": item["id"], "question": q,
            "tfidf":  {"precision_at_k": precision_at_k(tc,gt,q), "avg_relevance": avg_relevance(tc,gt,q)},
            "bm25":   {"precision_at_k": precision_at_k(bc,gt,q), "avg_relevance": avg_relevance(bc,gt,q)},
            "dense":  {"precision_at_k": precision_at_k(dc,gt,q), "avg_relevance": avg_relevance(dc,gt,q)},
            "hybrid": {"precision_at_k": precision_at_k(hc,gt,q), "avg_relevance": avg_relevance(hc,gt,q)},
        }
        results.append(row)
        log.info("  TF-IDF=%.2f | BM25=%.2f | Dense=%.2f | Hybrid=%.2f",
                 row["tfidf"]["precision_at_k"], row["bm25"]["precision_at_k"],
                 row["dense"]["precision_at_k"], row["hybrid"]["precision_at_k"])

    def mean(vals): return round(sum(vals)/len(vals), 4) if vals else 0.0

    summary = {
        n: {
            "avg_precision_at_k": mean([r[n]["precision_at_k"] for r in results]),
            "avg_relevance":      mean([r[n]["avg_relevance"]   for r in results]),
        } for n in ("tfidf", "bm25", "dense", "hybrid")
    }
    summary["questions_evaluated"] = len(results)
    summary["top_k"] = TOP_K

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_question": results}, f, indent=2, ensure_ascii=False)

    # ── Print comparison table ────────────────────────────────────────────────
    print("\n" + "="*70)
    print(f"  RETRIEVER COMPARISON  (top-{TOP_K}, n={len(results)} questions)")
    print("="*70)
    print(f"  {'Retriever':<10} {'Era':<12} {'Avg Precision@K':>18} {'Avg Relevance':>15}")
    print("-"*70)

    era = {"tfidf": "1970s", "bm25": "1990s", "dense": "2019+", "hybrid": "combined"}
    best = max(("tfidf","bm25","dense","hybrid"),
               key=lambda n: summary[n]["avg_precision_at_k"])

    for name in ("tfidf", "bm25", "dense", "hybrid"):
        s      = summary[name]
        marker = "  ◀ best" if name == best else ""
        print(f"  {name:<10} {era[name]:<12} "
              f"{s['avg_precision_at_k']:>18.4f} "
              f"{s['avg_relevance']:>15.4f}{marker}")

    print("="*70)
    print(f"\n  Saved → {OUTPUT_PATH}")

if __name__ == "__main__":
    compare_retrievers()