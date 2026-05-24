
import json
import re
import logging
from pathlib import Path


SCISPACY_PATH = Path("ner/scispacy_entities.json")
BIOBERT_PATH  = Path("ner/biobert_entities.json")
OUTPUT_PATH   = Path("ner/entities_per_chunk.json")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)



SYNONYMS: dict[str, str] = {

    # ── ESKAPE pathogens ──────────────────────────────────────────────────────
    "e. faecium":                    "enterococcus faecium",
    "e.faecium":                     "enterococcus faecium",
    "efaecium":                      "enterococcus faecium",
    "s. aureus":                     "staphylococcus aureus",
    "s.aureus":                      "staphylococcus aureus",
    "mrsa":                          "staphylococcus aureus",
    "methicillin-resistant s. aureus": "staphylococcus aureus",
    "k. pneumoniae":                 "klebsiella pneumoniae",
    "k.pneumoniae":                  "klebsiella pneumoniae",
    "kpneumoniae":                   "klebsiella pneumoniae",
    "a. baumannii":                  "acinetobacter baumannii",
    "a.baumannii":                   "acinetobacter baumannii",
    "crab":                          "acinetobacter baumannii",   # carbapenem-resistant AB
    "p. aeruginosa":                 "pseudomonas aeruginosa",
    "p.aeruginosa":                  "pseudomonas aeruginosa",
    "e. cloacae":                    "enterobacter cloacae",
    "e.cloacae":                     "enterobacter cloacae",
    "enterobacteriaceae":            "enterobacteriaceae",
    "cre":                           "carbapenem-resistant enterobacteriaceae",
    "cpe":                           "carbapenemase-producing enterobacteriaceae",

    # ── Resistance genes ──────────────────────────────────────────────────────
    "kpc":                           "kpc carbapenemase",
    "kpc-2":                         "kpc carbapenemase",
    "kpc-3":                         "kpc carbapenemase",
    "ndm":                           "ndm metallo-beta-lactamase",
    "ndm-1":                         "ndm metallo-beta-lactamase",
    "vim":                           "vim metallo-beta-lactamase",
    "imp":                           "imp metallo-beta-lactamase",
    "oxa-48":                        "oxa-48 carbapenemase",
    "mcr-1":                         "mcr-1 colistin resistance gene",
    "esbl":                          "extended-spectrum beta-lactamase",

    # ── Antibiotics ───────────────────────────────────────────────────────────
    "meropenem/vaborbactam":         "meropenem",
    "imipenem/cilastatin":           "imipenem",
    "piperacillin/tazobactam":       "piperacillin-tazobactam",
    "pip/tazo":                      "piperacillin-tazobactam",
    "pip-tazo":                      "piperacillin-tazobactam",
    "tmp-smx":                       "trimethoprim-sulfamethoxazole",
    "co-trimoxazole":                "trimethoprim-sulfamethoxazole",
    "cotrimoxazole":                 "trimethoprim-sulfamethoxazole",
    "polymyxin b":                   "colistin",    # same class, often interchangeable in papers
    "cefiderocol":                   "cefiderocol",
    "ceftazidime-avibactam":         "ceftazidime-avibactam",
    "caz-avi":                       "ceftazidime-avibactam",

    # ── Resistance mechanisms ─────────────────────────────────────────────────
    "outer membrane protein":        "outer membrane protein",
    "omp":                           "outer membrane protein",
    "efflux pump":                   "efflux pump",
    "mex":                           "mex efflux pump",
    "mic":                           "minimum inhibitory concentration",
    "minimum inhibitory concentration": "minimum inhibitory concentration",
}


def normalise_text(text: str) -> str:
    """Lowercase, strip, collapse internal spaces."""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def apply_synonym(text: str) -> str:
    """Map a normalised entity text to its canonical form if one exists."""
    return SYNONYMS.get(text, text)


def normalise_label(label: str) -> str:
    """
    Unify labels across the two models into a common taxonomy:
      CHEMICAL / DISEASE (scispaCy)  →  keep as-is
      PATHOGEN, MEDICINE, MEDICAL_CONDITION ... (BioBERT) → map to unified labels
    """
    label = label.upper()
    mapping = {
        "MEDICINE":           "DRUG",
        "CHEMICAL":           "DRUG",
        "PATHOGEN":           "PATHOGEN",
        "DISEASE":            "DISEASE",
        "MEDICAL_CONDITION":  "DISEASE",
        "GENE":               "GENE",
        "PROTEIN":            "PROTEIN",
        "BODY_PART":          "ANATOMY",
    }
    return mapping.get(label, label)


def merge_chunk_entities(sci_chunk: dict, bio_chunk: dict) -> dict:
    """
    Merge entity lists from both models for the same chunk.
    Deduplicates by (normalised_text, label) pair.
    """
    combined = []

    for ent in sci_chunk.get("entities", []) + bio_chunk.get("entities", []):
        norm_text  = normalise_text(ent["text"])
        canon_text = apply_synonym(norm_text)
        norm_label = normalise_label(ent["label"])

        combined.append({
            "text":           canon_text,
            "original_text":  ent["text"],
            "label":          norm_label,
        })

    # Deduplicate: keep only unique (text, label) pairs
    seen = set()
    unique = []
    for e in combined:
        key = (e["text"], e["label"])
        if key not in seen and e["text"]:   # skip empty strings
            seen.add(key)
            unique.append(e)

    return {
        "chunk_id":  sci_chunk["chunk_id"],
        "doc_id":    sci_chunk["doc_id"],
        "pubmed_id": sci_chunk["pubmed_id"],
        "title":     sci_chunk["title"],
        "text":      sci_chunk["text"],
        "entities":  unique,
        "drugs":     [e["text"] for e in unique if e["label"] == "DRUG"],
        "pathogens": [e["text"] for e in unique if e["label"] in ("PATHOGEN", "DISEASE")],
        "genes":     [e["text"] for e in unique if e["label"] in ("GENE", "PROTEIN")],
    }


def main():
    for path in (SCISPACY_PATH, BIOBERT_PATH):
        if not path.exists():
            log.error("Missing: %s  →  run the NER scripts first", path)
            return

    with open(SCISPACY_PATH, encoding="utf-8") as f:
        sci_data: list[dict] = json.load(f)
    with open(BIOBERT_PATH, encoding="utf-8") as f:
        bio_data: list[dict] = json.load(f)

    log.info("Loaded scispaCy: %d chunks, BioBERT: %d chunks", len(sci_data), len(bio_data))

   
    bio_index = {c["chunk_id"]: c for c in bio_data}

    merged = []
    for sci_chunk in sci_data:
        cid      = sci_chunk["chunk_id"]
        bio_chunk = bio_index.get(cid, {"entities": []})  
        merged.append(merge_chunk_entities(sci_chunk, bio_chunk))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    # Stats
    total_ents = sum(len(c["entities"]) for c in merged)
    total_drugs = sum(len(c["drugs"]) for c in merged)
    total_pathogens = sum(len(c["pathogens"]) for c in merged)
    total_genes = sum(len(c["genes"]) for c in merged)

    log.info("── Normalisation Summary ─────────────────────────────")
    log.info("  Chunks merged   : %d", len(merged))
    log.info("  Total entities  : %d", total_ents)
    log.info("  Drugs           : %d", total_drugs)
    log.info("  Pathogens/Disease:%d", total_pathogens)
    log.info("  Genes/Proteins  : %d", total_genes)
    log.info("Saved → %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()