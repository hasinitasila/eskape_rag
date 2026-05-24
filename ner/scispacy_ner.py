
import json
import logging
from pathlib import Path

import spacy

INPUT_PATH  = Path("data/chunks.json")
OUTPUT_PATH = Path("ner/scispacy_entities.json")
MODEL_NAME  = "en_ner_bc5cdr_md"      
BATCH_SIZE  = 64                       

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def load_model():
    
    try:
        nlp = spacy.load(MODEL_NAME)
        log.info("Loaded model: %s", MODEL_NAME)
        return nlp
    except OSError:
        log.error(
            "Model '%s' not found.\n"
            "Run this to install it:\n"
            "  pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/"
            "releases/v0.5.3/en_ner_bc5cdr_md-0.5.3.tar.gz",
            MODEL_NAME,
        )
        raise


def extract_entities(nlp, chunks: list[dict]) -> list[dict]:
    
    results = []
    texts = [c["text"] for c in chunks]

    log.info("Running NER on %d chunks (batch_size=%d)...", len(chunks), BATCH_SIZE)

    for i, doc in enumerate(nlp.pipe(texts, batch_size=BATCH_SIZE)):
        chunk = chunks[i]

        entities = [
            {
                "text":  ent.text,
                "label": ent.label_,      
                "start": ent.start_char,
                "end":   ent.end_char,
            }
            for ent in doc.ents
        ]

        results.append({
            "chunk_id": chunk.get("chunk_id", f"chunk_{i:06d}"),
            "doc_id":   chunk.get("doc_id", chunk.get("pubmed_id", f"doc_{i:06d}")),
            "pubmed_id":chunk.get("pubmed_id", ""),
            "title":    chunk.get("title", ""),
            "text":     chunk["text"],
            "entities": entities,
        })

        if (i + 1) % 500 == 0:
            log.info("  Processed %d / %d chunks", i + 1, len(chunks))

    return results


def print_stats(results: list[dict]):
   
    total_ents   = sum(len(r["entities"]) for r in results)
    chunks_with  = sum(1 for r in results if r["entities"])
    chemicals    = sum(
        1 for r in results for e in r["entities"] if e["label"] == "CHEMICAL"
    )
    diseases     = sum(
        1 for r in results for e in r["entities"] if e["label"] == "DISEASE"
    )

    log.info("── NER Summary ───────────────────────────────────────")
    log.info("  Chunks processed         : %d", len(results))
    log.info("  Chunks with ≥1 entity    : %d  (%.0f%%)",
             chunks_with, 100 * chunks_with / max(len(results), 1))
    log.info("  Total entities found     : %d", total_ents)
    log.info("  CHEMICAL (drug) tags     : %d", chemicals)
    log.info("  DISEASE  (pathogen) tags : %d", diseases)

    log.info("── Sample output (first 3 chunks with entities) ─────")
    shown = 0
    for r in results:
        if r["entities"] and shown < 3:
            log.info("  chunk: %s", r["chunk_id"])
            log.info("  text : %s...", r["text"][:120])
            for e in r["entities"][:5]:
                log.info("    [%s] %s", e["label"], e["text"])
            shown += 1


def main():
    if not INPUT_PATH.exists():
        log.error("Input not found: %s ", INPUT_PATH)
        return

    with open(INPUT_PATH, encoding="utf-8") as f:
        chunks: list[dict] = json.load(f)
    log.info("Loaded %d chunks from %s", len(chunks), INPUT_PATH)

    nlp     = load_model()
    results = extract_entities(nlp, chunks)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print_stats(results)
    log.info("Saved → %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()