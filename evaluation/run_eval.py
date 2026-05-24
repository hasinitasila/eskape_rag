"""
METRICS:
  1. ROUGE-L       — word overlap between generated answer and ground truth
  2. BERTScore     — semantic similarity using sentence embeddings
  3. Faithfulness  — fraction of answer sentences grounded in retrieved chunks

INPUT:  evaluation/eval_dataset.json
OUTPUT: evaluation/eval_results.json   (scores per question)
        evaluation/eval_summary.json   (aggregate statistics)
"""

import sys, json, logging, re
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))
from rag.pipeline import RAGPipeline

EVAL_DATASET_PATH = Path("evaluation/eval_dataset.json")
RESULTS_PATH      = Path("evaluation/eval_results.json")
SUMMARY_PATH      = Path("evaluation/eval_summary.json")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def rouge_l_score(hypothesis: str, reference: str) -> float:
    def lcs(x, y):
        m, n = len(x), len(y)
        dp = [[0]*(n+1) for _ in range(m+1)]
        for i in range(1, m+1):
            for j in range(1, n+1):
                dp[i][j] = dp[i-1][j-1]+1 if x[i-1]==y[j-1] else max(dp[i-1][j], dp[i][j-1])
        return dp[m][n]
    h, r = hypothesis.lower().split(), reference.lower().split()
    if not h or not r: return 0.0
    l = lcs(h, r)
    p, rc = l/len(h), l/len(r)
    return round(2*p*rc/(p+rc), 4) if p+rc else 0.0


def bertscore_f1(hypothesis: str, reference: str) -> float:
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        embs  = model.encode([hypothesis, reference], convert_to_numpy=True)
        h, r  = embs[0], embs[1]
        score = float(np.dot(h, r) / (np.linalg.norm(h) * np.linalg.norm(r)))
        return round(max(0.0, score), 4)
    except Exception as e:
        log.warning("BERTScore failed: %s", e)
        return 0.0


def faithfulness_score(answer: str, chunks: list) -> float:
    STOPWORDS = {"a","an","the","and","or","in","on","to","for","of","with",
                 "by","is","are","was","were","it","this","that","as","not",
                 "be","been","have","has","had","do","does","did","its","their"}
    chunk_words = set()
    for chunk in chunks:
        text = getattr(chunk, "text", "") or chunk.get("text", "")
        chunk_words.update(w for w in re.split(r"\W+", text.lower())
                           if len(w) > 3 and w not in STOPWORDS)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip())
                 if len(s.split()) > 3]
    if not sentences: return 0.0
    grounded = sum(1 for s in sentences
                   if set(re.split(r"\W+", s.lower())) & chunk_words)
    return round(grounded / len(sentences), 4)


def run_evaluation():
    if not EVAL_DATASET_PATH.exists():
        log.error("Eval dataset not found — run create_eval_dataset.py first")
        return

    with open(EVAL_DATASET_PATH, encoding="utf-8") as f:
        eval_data = json.load(f)[:5]
    log.info("Loaded %d evaluation questions", len(eval_data))

    pipeline = RAGPipeline(top_k=5)
    results  = []

    for i, item in enumerate(eval_data, 1):
        qid, question, gt = item["id"], item["question"], item["ground_truth"]
        log.info("[%d/%d] %s: %s", i, len(eval_data), qid, question[:60])

        try:
            output = pipeline.ask(question)
            answer = output["answer"]
            chunks = output["chunks"]
            rl     = rouge_l_score(answer, gt)
            bs     = bertscore_f1(answer, gt)
            faith  = faithfulness_score(answer, chunks)
            log.info("  ROUGE-L=%.3f  BERTScore=%.3f  Faithfulness=%.3f", rl, bs, faith)
            result = {
                "id": qid, "question": question, "ground_truth": gt,
                "answer": answer, "category": item.get("category",""),
                "pathogen": item.get("pathogen",""),
                "rouge_l": rl, "bertscore_f1": bs, "faithfulness": faith,
                "num_sources": len(output["sources"]),
                "retriever_used": chunks[0].source if chunks else "none",
            }
        except Exception as e:
            log.error("  Failed: %s", e)
            result = {
                "id": qid, "question": question, "ground_truth": gt,
                "answer": f"ERROR: {e}", "category": item.get("category",""),
                "pathogen": item.get("pathogen",""),
                "rouge_l": 0.0, "bertscore_f1": 0.0, "faithfulness": 0.0,
                "num_sources": 0, "retriever_used": "none",
            }
        results.append(result)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    def mean(vals): return round(sum(vals)/len(vals), 4) if vals else 0.0

    overall = {
        "total_questions":  len(results),
        "avg_rouge_l":      mean([r["rouge_l"]      for r in results]),
        "avg_bertscore_f1": mean([r["bertscore_f1"] for r in results]),
        "avg_faithfulness": mean([r["faithfulness"]  for r in results]),
    }
    by_category = defaultdict(list)
    for r in results: by_category[r["category"]].append(r)

    category_summary = {
        cat: {
            "count": len(items),
            "avg_rouge_l":      mean([i["rouge_l"]      for i in items]),
            "avg_bertscore_f1": mean([i["bertscore_f1"] for i in items]),
            "avg_faithfulness": mean([i["faithfulness"]  for i in items]),
        }
        for cat, items in by_category.items()
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump({"overall": overall, "by_category": category_summary},
                  f, indent=2, ensure_ascii=False)

    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"  Questions evaluated : {overall['total_questions']}")
    print(f"  Avg ROUGE-L         : {overall['avg_rouge_l']:.4f}")
    print(f"  Avg BERTScore F1    : {overall['avg_bertscore_f1']:.4f}")
    print(f"  Avg Faithfulness    : {overall['avg_faithfulness']:.4f}")
    print("\nBy category:")
    for cat, s in category_summary.items():
        print(f"  {cat:<22} ROUGE={s['avg_rouge_l']:.3f}  "
              f"BERT={s['avg_bertscore_f1']:.3f}  "
              f"Faith={s['avg_faithfulness']:.3f}  (n={s['count']})")
    print(f"\nResults → {RESULTS_PATH}")
    print(f"Summary → {SUMMARY_PATH}")


if __name__ == "__main__":
    run_evaluation()