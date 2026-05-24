import json
import time
import os
from pymed import PubMed
from tqdm import tqdm

# ── configuration ──────────────────────────────────────────────────────────────
EMAIL = "your_email@example.com"  
MAX_PER_QUERY = 800                
OUTPUT_PATH = "data/raw_abstracts.json"

SEARCH_QUERIES = [
    "ESKAPE pathogens antibiotic resistance",
    "Enterococcus faecium vancomycin resistance",
    "Staphylococcus aureus MRSA methicillin resistance",
    "Klebsiella pneumoniae carbapenem resistance",
    "Klebsiella pneumoniae KPC resistance mechanisms",
    "Acinetobacter baumannii multidrug resistance",
    "Pseudomonas aeruginosa fluoroquinolone resistance",
    "Enterobacter cloacae beta-lactam resistance",
    "ESKAPE biofilm resistance treatment",
    "carbapenem resistant Enterobacteriaceae treatment",
]

# ── main fetch function ─────────────────────────────────────────────────────────
def fetch_abstracts():
    pubmed = PubMed(tool="ESKAPEResearchTool", email=EMAIL)
    all_results = []
    seen_pmids = set()   # track duplicates across queries

    for query in SEARCH_QUERIES:
        print(f"\nSearching: '{query}'")

        try:
            results = list(pubmed.query(query, max_results=MAX_PER_QUERY))
        except Exception as e:
            print(f"  Query failed: {e}. Skipping.")
            continue

        new_count = 0
        for article in tqdm(results, desc="  Parsing"):
            try:
                
                pmid = str(article.pubmed_id).strip().split("\n")[0]

                if pmid in seen_pmids:
                    continue  

                
                abstract = article.abstract
                if not abstract or len(abstract.strip()) < 50:
                    continue 

               
                authors = []
                if article.authors:
                    for a in article.authors:
                        name = f"{a.get('firstname', '')} {a.get('lastname', '')}".strip()
                        if name:
                            authors.append(name)

                
                year = None
                if article.publication_date:
                    year = str(article.publication_date)[:4]

                record = {
                    "pmid": pmid,
                    "title": article.title or "",
                    "abstract": abstract.strip(),
                    "authors": authors,
                    "year": year,
                    "journal": article.journal or "",
                    "query_source": query,  
                }

                all_results.append(record)
                seen_pmids.add(pmid)
                new_count += 1

            except Exception as e:
                
                continue

        print(f"  Got {new_count} new abstracts (total so far: {len(all_results)})")

        
        time.sleep(1)

    return all_results


def main():
    os.makedirs("data", exist_ok=True)

    print("=" * 60)
    print("ESKAPE PubMed Fetcher")
    print(f"Queries: {len(SEARCH_QUERIES)}")
    print(f"Max per query: {MAX_PER_QUERY}")
    print("=" * 60)

    abstracts = fetch_abstracts()

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(abstracts, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"Done! Saved {len(abstracts)} unique abstracts")
    print(f"Output: {OUTPUT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()