
import json
import logging
from pathlib import Path
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification


INPUT_PATH   = Path("data/chunks.json")
OUTPUT_PATH  = Path("ner/biobert_entities.json")
MODEL_NAME   = "blaze999/Medical-NER"
BATCH_SIZE   = 16     
MAX_LENGTH   = 512   

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def load_pipeline():
    log.info("Loading BioBERT NER model: %s  (first run downloads ~420 MB)", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, model_max_length=512)
    model     = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
    ner_pipe  = pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
    )
    log.info("Model loaded.")
    return ner_pipe


def run_ner_on_chunks(ner_pipe, chunks: list[dict]) -> list[dict]:
    
    results = []
    texts   = [c["text"][:MAX_LENGTH * 4] for c in chunks]  

    log.info("Running BioBERT NER on %d chunks...", len(chunks))

    
    for batch_start in range(0, len(chunks), BATCH_SIZE):
        batch_chunks = chunks[batch_start : batch_start + BATCH_SIZE]
        batch_texts  = texts[batch_start  : batch_start + BATCH_SIZE]

        try:
            batch_outputs = ner_pipe(batch_texts, batch_size=BATCH_SIZE, truncation=True, max_length=512)
        except Exception as exc:
            log.warning("Batch %d failed: %s — filling with empty entities", batch_start, exc)
            batch_outputs = [[] for _ in batch_texts]

        for idx, (chunk, raw_ents) in enumerate(zip(batch_chunks, batch_outputs)):
            entities = [
                {
                    "text":  ent["word"].strip(),
                    "label": ent["entity_group"],
                    "start": ent.get("start", 0),
                    "end":   ent.get("end",   0),
                    "score": round(float(ent["score"]), 4),
                }
                for ent in raw_ents
                if ent["score"] >= 0.80       
                and len(ent["word"].strip()) > 1   
            ]

            results.append({
                "chunk_id": chunk.get("chunk_id", f"chunk_{batch_start+idx:06d}"),
                "doc_id":   chunk.get("doc_id", chunk.get("pubmed_id", "")),
                "pubmed_id":chunk.get("pubmed_id", ""),
                "title":    chunk.get("title", ""),
                "text":     chunk["text"],
                "entities": entities,
            })

        if (batch_start + BATCH_SIZE) % 200 == 0 or batch_start == 0:
            log.info("  Processed %d / %d chunks",
                     min(batch_start + BATCH_SIZE, len(chunks)), len(chunks))

    return results


def print_stats(results: list[dict]):
    from collections import Counter
    label_counts = Counter(
        e["label"] for r in results for e in r["entities"]
    )
    total = sum(label_counts.values())
    log.info("── BioBERT NER Summary ───────────────────────────────")
    log.info("  Total entities found: %d", total)
    for label, count in label_counts.most_common():
        log.info("  %-25s : %d", label, count)


def main():
    if not INPUT_PATH.exists():
        log.error("Input not found: %s ", INPUT_PATH)
        return

    with open(INPUT_PATH, encoding="utf-8") as f:
        chunks: list[dict] = json.load(f)
    log.info("Loaded %d chunks", len(chunks))

    ner_pipe = load_pipeline()
    results  = run_ner_on_chunks(ner_pipe, chunks)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print_stats(results)
    log.info("Saved → %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()