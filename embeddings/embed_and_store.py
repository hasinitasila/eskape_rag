
import json
import logging
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings


INPUT_PATH      = Path("ner/entities_per_chunk.json")
CHROMA_DIR      = Path("embeddings/chroma_store")
COLLECTION_NAME = "eskape_chunks"
MODEL_NAME      = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE      = 128     

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def load_chunks(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_metadata(chunk: dict) -> dict:
    
    return {
        "doc_id":           chunk.get("doc_id", ""),
        "pubmed_id":        chunk.get("pubmed_id", ""),
        "title":            chunk.get("title", "")[:500],   # cap length
        "chunk_index":      str(chunk.get("chunk_index", 0)),
        "drugs":            ", ".join(chunk.get("drugs", []))[:300],
        "pathogens":        ", ".join(chunk.get("pathogens", []))[:300],
        "genes":            ", ".join(chunk.get("genes", []))[:300],
    }


def embed_and_store(chunks: list[dict]):
    # ── Load embedding model ─────────────────────────────────────────────────
    log.info("Loading embedding model: %s", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    log.info("Model loaded. Embedding dimension: %d", model.get_sentence_embedding_dimension())

    # ── Connect to ChromaDB ──────────────────────────────────────────────────
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

   
    try:
        client.delete_collection(COLLECTION_NAME)
        log.info("Deleted existing collection '%s' for fresh build", COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},   # cosine similarity for semantic search
    )
    log.info("Created ChromaDB collection: '%s'", COLLECTION_NAME)

    
    total = len(chunks)
    log.info("Embedding %d chunks in batches of %d...", total, BATCH_SIZE)

    for batch_start in range(0, total, BATCH_SIZE):
        batch = chunks[batch_start : batch_start + BATCH_SIZE]

        texts     = [c["text"] for c in batch]
        ids       = [c.get("chunk_id", f"chunk_{batch_start+i:06d}") for i, c in enumerate(batch)]
        metadatas = [build_metadata(c) for c in batch]

       
        embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)

        collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
        )

        if (batch_start + BATCH_SIZE) % 1000 == 0 or batch_start == 0:
            log.info("  Stored %d / %d chunks",
                     min(batch_start + BATCH_SIZE, total), total)

    log.info("── Embedding Summary ─────────────────────────────────")
    log.info("  Total chunks embedded : %d", collection.count())
    log.info("  ChromaDB location     : %s", CHROMA_DIR.resolve())
    log.info("✅  Done — ChromaDB is ready for semantic search")


def main():
    if not INPUT_PATH.exists():
        log.error("Input not found: %s  →  run normalize_entities.py first", INPUT_PATH)
        return

    chunks = load_chunks(INPUT_PATH)
    log.info("Loaded %d chunks from %s", len(chunks), INPUT_PATH)
    embed_and_store(chunks)


if __name__ == "__main__":
    main()