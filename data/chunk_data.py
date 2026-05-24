import json
import os
from tqdm import tqdm

INPUT_PATH  = "data/processed_abstracts.json"
OUTPUT_PATH = "data/chunks.json"

CHUNK_SIZE    = 150   
OVERLAP_WORDS = 20   
MIN_CHUNK_WORDS = 40  


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split text into overlapping word-based chunks.
    Returns a list of chunk strings.
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]

        if len(chunk_words) >= MIN_CHUNK_WORDS:
            chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break   

        
        start += chunk_size - overlap

    return chunks


def main():
    print("=" * 60)
    print("ESKAPE Text Chunker")
    print(f"Chunk size: {CHUNK_SIZE} words | Overlap: {OVERLAP_WORDS} words")
    print("=" * 60)

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        abstracts = json.load(f)

    print(f"Input: {len(abstracts)} cleaned abstracts")

    all_chunks = []
    total_chunk_count = 0

    for record in tqdm(abstracts, desc="Chunking"):
        text   = record["abstract"]
        pmid   = record["pmid"]
        title  = record["title"]

        
        text_chunks = chunk_text(text, CHUNK_SIZE, OVERLAP_WORDS)

        for i, chunk_text_str in enumerate(text_chunks):
            chunk_id = f"{pmid}_{i}"   

            all_chunks.append({
                "chunk_id":    chunk_id,
                "text":        chunk_text_str,
                "pmid":        pmid,
                "title":       title,
                "authors":     record.get("authors", []),
                "year":        record.get("year", ""),
                "journal":     record.get("journal", ""),
                "chunk_index": i,
                "word_count":  len(chunk_text_str.split()),
            })
            total_chunk_count += 1

    
    os.makedirs("data", exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    avg_chunks = total_chunk_count / len(abstracts) if abstracts else 0

    print(f"\nResults:")
    print(f"  Abstracts processed: {len(abstracts)}")
    print(f"  Total chunks:        {total_chunk_count}")
    print(f"  Avg chunks/abstract: {avg_chunks:.1f}")
    print(f"\nOutput: {OUTPUT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()