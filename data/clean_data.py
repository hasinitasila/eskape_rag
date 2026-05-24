import json
import re
import os
from tqdm import tqdm

INPUT_PATH  = "data/raw_abstracts.json"
OUTPUT_PATH = "data/processed_abstracts.json"

MIN_WORDS = 80

RESISTANCE_KEYWORDS = [
    "resistance", "resistant", "antibiotic", "antimicrobial",
    "beta-lactam", "carbapenem", "vancomycin", "methicillin",
    "fluoroquinolone", "multidrug", "MDR", "XDR", "PDR",
    "MIC", "minimum inhibitory", "susceptibility", "susceptible",
    "biofilm", "efflux pump", "plasmid", "gene transfer",
    "KPC", "NDM", "OXA", "MRSA", "VRE", "ESBL",
]


HTML_PATTERN = re.compile(r"<[^>]+>")           
WHITESPACE_PATTERN = re.compile(r"\s+")         
COPYRIGHT_PATTERN = re.compile(                  
    r"©.*$|Copyright.*$|All rights reserved.*$",
    re.IGNORECASE
)


def clean_text(text: str) -> str:
    """Remove HTML, normalize whitespace, strip copyright lines."""
    text = HTML_PATTERN.sub(" ", text)
    text = COPYRIGHT_PATTERN.sub("", text)
    text = WHITESPACE_PATTERN.sub(" ", text)
    return text.strip()


def is_english(text: str) -> bool:
    """
    Simple heuristic: if >85% of characters are ASCII, likely English.
    Not perfect but fast and good enough for our corpus.
    """
    if not text:
        return False
    ascii_count = sum(1 for c in text if ord(c) < 128)
    return (ascii_count / len(text)) > 0.85


def has_resistance_content(title: str, abstract: str) -> bool:
    """Check if paper actually discusses resistance."""
    combined = (title + " " + abstract).lower()
    return any(kw.lower() in combined for kw in RESISTANCE_KEYWORDS)


def word_count(text: str) -> int:
    return len(text.split())


def main():
    print("=" * 60)
    print("ESKAPE Data Cleaner")
    print("=" * 60)

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    print(f"Input: {len(raw)} abstracts")

    processed = []
    stats = {
        "too_short": 0,
        "not_english": 0,
        "no_resistance_keywords": 0,
        "passed": 0,
    }

    seen_titles = set()

    for record in tqdm(raw, desc="Cleaning"):
        title    = clean_text(record.get("title", ""))
        abstract = clean_text(record.get("abstract", ""))

        # filter 1: minimum length
        if word_count(abstract) < MIN_WORDS:
            stats["too_short"] += 1
            continue

        # filter 2: english only
        if not is_english(abstract):
            stats["not_english"] += 1
            continue

        # filter 3: must discuss resistance
        if not has_resistance_content(title, abstract):
            stats["no_resistance_keywords"] += 1
            continue

        # filter 4: deduplicate by title (case-insensitive, stripped)
        title_key = title.lower().strip()
        if title_key in seen_titles:
            continue
        seen_titles.add(title_key)

        
        processed.append({
            "pmid":         record.get("pmid", ""),
            "title":        title,
            "abstract":     abstract,
            "authors":      record.get("authors", []),
            "year":         record.get("year", ""),
            "journal":      record.get("journal", ""),
            "word_count":   word_count(abstract),
            "query_source": record.get("query_source", ""),
        })
        stats["passed"] += 1

    
    os.makedirs("data", exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(processed, f, indent=2, ensure_ascii=False)

    print("\nFilter report:")
    print(f"  Too short (< {MIN_WORDS} words):   {stats['too_short']}")
    print(f"  Not English:                     {stats['not_english']}")
    print(f"  No resistance keywords:          {stats['no_resistance_keywords']}")
    print(f"  Passed all filters:              {stats['passed']}")
    print(f"\nOutput: {OUTPUT_PATH}")
    


if __name__ == "__main__":
    main()