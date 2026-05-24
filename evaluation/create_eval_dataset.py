
import json
from pathlib import Path

OUTPUT_PATH = Path("evaluation/eval_dataset.json")

# ── 30 hand-written Q&A pairs ─────────────────────────────────────────────────
# Ground truths are SHORT expected answer summaries (2-4 sentences).
# The evaluation scripts will compare LLM answers against these.

EVAL_DATASET = [

    # ── Klebsiella pneumoniae (6 questions) ───────────────────────────────────
    {
        "id": "q001",
        "question": "Which drugs are still active against carbapenem-resistant Klebsiella pneumoniae?",
        "ground_truth": "Colistin and tigecycline are the most commonly active agents against carbapenem-resistant Klebsiella pneumoniae. Ceftazidime-avibactam has shown activity against KPC-producing strains. Combination therapy is often required due to high MIC values.",
        "category": "treatment",
        "pathogen": "klebsiella pneumoniae"
    },
    {
        "id": "q002",
        "question": "What is the KPC carbapenemase and how does it cause resistance?",
        "ground_truth": "KPC (Klebsiella pneumoniae carbapenemase) is a serine beta-lactamase that hydrolyses carbapenem antibiotics. It is encoded on transferable plasmids, enabling rapid spread between strains. KPC-producing isolates typically show resistance to all beta-lactam antibiotics.",
        "category": "gene_function",
        "pathogen": "klebsiella pneumoniae"
    },
    {
        "id": "q003",
        "question": "How does NDM-1 differ from KPC in terms of resistance mechanism?",
        "ground_truth": "NDM-1 is a metallo-beta-lactamase that uses zinc ions to hydrolyse carbapenems, while KPC is a serine beta-lactamase. NDM-1 is not inhibited by avibactam, making ceftazidime-avibactam ineffective against NDM-producing strains. Both are plasmid-encoded.",
        "category": "resistance_mechanism",
        "pathogen": "klebsiella pneumoniae"
    },
    {
        "id": "q004",
        "question": "What is the global prevalence of KPC-producing Klebsiella pneumoniae?",
        "ground_truth": "KPC-producing Klebsiella pneumoniae is endemic in parts of the United States, Italy, Greece, Israel, and China. It has spread globally through healthcare-associated transmission. KPC-2 and KPC-3 are the most common variants.",
        "category": "epidemiology",
        "pathogen": "klebsiella pneumoniae"
    },
    {
        "id": "q005",
        "question": "What combination therapies are used for KPC-producing Klebsiella infections?",
        "ground_truth": "Common combination regimens include colistin plus carbapenem, tigecycline plus colistin, and meropenem plus colistin. Ceftazidime-avibactam plus aztreonam is used for NDM co-producers. Combination therapy shows better outcomes than monotherapy.",
        "category": "treatment",
        "pathogen": "klebsiella pneumoniae"
    },
    {
        "id": "q006",
        "question": "How do outer membrane protein mutations contribute to carbapenem resistance in Klebsiella?",
        "ground_truth": "Loss of outer membrane proteins OmpK35 and OmpK36 reduces permeability to carbapenems in Klebsiella pneumoniae. This mechanism often acts synergistically with beta-lactamase production. OmpK36 loss combined with ESBL or AmpC production can confer carbapenem resistance.",
        "category": "resistance_mechanism",
        "pathogen": "klebsiella pneumoniae"
    },

    # ── Pseudomonas aeruginosa (5 questions) ──────────────────────────────────
    {
        "id": "q007",
        "question": "What resistance mechanisms does Pseudomonas aeruginosa use against fluoroquinolones?",
        "ground_truth": "Pseudomonas aeruginosa resists fluoroquinolones through mutations in gyrA and parC genes (target site mutations), overexpression of MexAB-OprM and MexCD-OprJ efflux pumps, and reduced outer membrane permeability via OprD loss. These mechanisms frequently co-occur.",
        "category": "resistance_mechanism",
        "pathogen": "pseudomonas aeruginosa"
    },
    {
        "id": "q008",
        "question": "Which antibiotics are used to treat multidrug-resistant Pseudomonas aeruginosa?",
        "ground_truth": "Colistin and polymyxin B are last-resort options for MDR Pseudomonas aeruginosa. Ceftolozane-tazobactam and ceftazidime-avibactam show activity against some MDR strains. Combination therapy with aminoglycosides or carbapenems is often used.",
        "category": "treatment",
        "pathogen": "pseudomonas aeruginosa"
    },
    {
        "id": "q009",
        "question": "What is the role of MexAB-OprM efflux pump in Pseudomonas aeruginosa resistance?",
        "ground_truth": "MexAB-OprM is a major efflux pump system in Pseudomonas aeruginosa that expels multiple antibiotic classes including fluoroquinolones, beta-lactams, and macrolides. Overexpression of this system leads to multidrug resistance. It is constitutively expressed and inducible.",
        "category": "resistance_mechanism",
        "pathogen": "pseudomonas aeruginosa"
    },
    {
        "id": "q010",
        "question": "How does OprD loss contribute to carbapenem resistance in Pseudomonas aeruginosa?",
        "ground_truth": "OprD is an outer membrane porin that facilitates carbapenem uptake in Pseudomonas aeruginosa. Loss or downregulation of OprD reduces carbapenem permeability, leading to imipenem resistance. OprD loss combined with efflux pump overexpression can cause high-level resistance.",
        "category": "resistance_mechanism",
        "pathogen": "pseudomonas aeruginosa"
    },
    {
        "id": "q011",
        "question": "What is the epidemiology of carbapenem-resistant Pseudomonas aeruginosa in ICU settings?",
        "ground_truth": "Carbapenem-resistant Pseudomonas aeruginosa is a major cause of ICU-acquired infections globally. Rates vary by region but can exceed 30% in some settings. Risk factors include prolonged hospitalisation, mechanical ventilation, and prior antibiotic use.",
        "category": "epidemiology",
        "pathogen": "pseudomonas aeruginosa"
    },

    # ── Acinetobacter baumannii (4 questions) ─────────────────────────────────
    {
        "id": "q012",
        "question": "What treatment options exist for carbapenem-resistant Acinetobacter baumannii?",
        "ground_truth": "Colistin (polymyxin E) is the primary treatment for carbapenem-resistant Acinetobacter baumannii. Sulbactam has intrinsic activity and is used in combination. Tigecycline and rifampicin-based combinations are also used despite limited evidence.",
        "category": "treatment",
        "pathogen": "acinetobacter baumannii"
    },
    {
        "id": "q013",
        "question": "How does OXA-23 carbapenemase contribute to resistance in Acinetobacter baumannii?",
        "ground_truth": "OXA-23 is a class D oxacillinase carbapenemase prevalent in Acinetobacter baumannii. It hydrolyses carbapenems but with lower efficiency than class B metallo-beta-lactamases. OXA-23 is often chromosomally encoded and associated with IS elements that enhance expression.",
        "category": "gene_function",
        "pathogen": "acinetobacter baumannii"
    },
    {
        "id": "q014",
        "question": "What is the global spread pattern of carbapenem-resistant Acinetobacter baumannii?",
        "ground_truth": "Carbapenem-resistant Acinetobacter baumannii has spread globally, particularly in Mediterranean countries, Asia, and Middle East. Hospital outbreaks are common in ICUs. International clonal lineages (global clones 1 and 2) account for most clinical isolates.",
        "category": "epidemiology",
        "pathogen": "acinetobacter baumannii"
    },
    {
        "id": "q015",
        "question": "How does colistin resistance develop in Acinetobacter baumannii?",
        "ground_truth": "Colistin resistance in Acinetobacter baumannii arises through modifications of lipid A in the outer membrane, reducing the binding target of colistin. Mutations in pmrAB, lpxACD, and eptA genes are involved. Complete loss of lipid A (LPS-deficient mutants) confers high-level resistance.",
        "category": "resistance_mechanism",
        "pathogen": "acinetobacter baumannii"
    },

    # ── Staphylococcus aureus / MRSA (4 questions) ────────────────────────────
    {
        "id": "q016",
        "question": "How does MRSA resist beta-lactam antibiotics?",
        "ground_truth": "MRSA resists beta-lactams through the mecA gene which encodes PBP2a (penicillin-binding protein 2a), an altered transpeptidase with low affinity for beta-lactam antibiotics. PBP2a allows cell wall synthesis to continue in the presence of beta-lactams. The mecA gene is carried on the SCCmec mobile element.",
        "category": "resistance_mechanism",
        "pathogen": "staphylococcus aureus"
    },
    {
        "id": "q017",
        "question": "What antibiotics are used to treat MRSA infections?",
        "ground_truth": "Vancomycin is the first-line treatment for serious MRSA infections. Daptomycin, linezolid, and tedizolid are alternatives. Ceftaroline is a beta-lactam active against MRSA due to its affinity for PBP2a. Trimethoprim-sulfamethoxazole and doxycycline are used for community-acquired MRSA.",
        "category": "treatment",
        "pathogen": "staphylococcus aureus"
    },
    {
        "id": "q018",
        "question": "What is vancomycin-intermediate Staphylococcus aureus (VISA) and how does it arise?",
        "ground_truth": "VISA strains have reduced susceptibility to vancomycin with MIC 4-8 mg/L. Resistance arises through thickening of the cell wall, which traps vancomycin before it reaches its target. This is not mediated by a single gene but results from multiple mutations affecting cell wall synthesis.",
        "category": "resistance_mechanism",
        "pathogen": "staphylococcus aureus"
    },
    {
        "id": "q019",
        "question": "What is the epidemiology of community-acquired MRSA?",
        "ground_truth": "Community-acquired MRSA (CA-MRSA) emerged in the 1990s in patients without healthcare exposure. USA300 is the dominant CA-MRSA clone in North America. CA-MRSA typically causes skin and soft tissue infections and carries the Panton-Valentine leukocidin (PVL) toxin gene.",
        "category": "epidemiology",
        "pathogen": "staphylococcus aureus"
    },

    # ── Enterococcus faecium (3 questions) ────────────────────────────────────
    {
        "id": "q020",
        "question": "How does vancomycin resistance arise in Enterococcus faecium?",
        "ground_truth": "Vancomycin resistance in Enterococcus faecium is mediated by van gene clusters (vanA, vanB) that reprogramme cell wall synthesis to use D-Ala-D-Lac instead of D-Ala-D-Ala, reducing vancomycin binding affinity 1000-fold. VanA confers high-level resistance to both vancomycin and teicoplanin.",
        "category": "resistance_mechanism",
        "pathogen": "enterococcus faecium"
    },
    {
        "id": "q021",
        "question": "What antibiotics are active against vancomycin-resistant Enterococcus faecium?",
        "ground_truth": "Linezolid and daptomycin are the primary agents for VRE faecium infections. Tigecycline has activity but limited clinical data. Newer agents like tedizolid and dalbavancin show in vitro activity. Combination therapy may be needed for serious infections.",
        "category": "treatment",
        "pathogen": "enterococcus faecium"
    },
    {
        "id": "q022",
        "question": "What is the epidemiology of vancomycin-resistant Enterococcus in hospitals?",
        "ground_truth": "VRE is a leading cause of hospital-acquired infections, particularly in immunocompromised patients. VanA-type VRE is dominant in the United States while VanB is more common in Australia. Nosocomial spread occurs through contaminated surfaces and healthcare worker hands.",
        "category": "epidemiology",
        "pathogen": "enterococcus faecium"
    },

    # ── Enterobacter cloacae (3 questions) ────────────────────────────────────
    {
        "id": "q023",
        "question": "How does AmpC beta-lactamase contribute to resistance in Enterobacter cloacae?",
        "ground_truth": "Enterobacter cloacae has a chromosomal AmpC beta-lactamase that can be stably derepressed, conferring resistance to third-generation cephalosporins. Derepression occurs through mutations in the ampD regulatory gene. AmpC is not inhibited by clavulanate.",
        "category": "resistance_mechanism",
        "pathogen": "enterobacter cloacae"
    },
    {
        "id": "q024",
        "question": "What treatment options are available for multidrug-resistant Enterobacter cloacae?",
        "ground_truth": "Carbapenems are the treatment of choice for AmpC-overproducing Enterobacter cloacae. For carbapenem-resistant strains, colistin, tigecycline, and ceftazidime-avibactam are options. Fosfomycin may be used in combination for urinary tract infections.",
        "category": "treatment",
        "pathogen": "enterobacter cloacae"
    },
    {
        "id": "q025",
        "question": "How common is ESBL production in Enterobacter cloacae clinical isolates?",
        "ground_truth": "ESBL production in Enterobacter cloacae is less common than in Klebsiella pneumoniae and E. coli, as the intrinsic AmpC already provides cephalosporin resistance. CTX-M type ESBLs have been reported in Enterobacter. Co-production of AmpC and ESBL complicates treatment.",
        "category": "epidemiology",
        "pathogen": "enterobacter cloacae"
    },

    # ── Cross-cutting / general (5 questions) ─────────────────────────────────
    {
        "id": "q026",
        "question": "What is the role of plasmids in the spread of antibiotic resistance among ESKAPE pathogens?",
        "ground_truth": "Plasmids are the primary vehicle for horizontal transfer of resistance genes among ESKAPE pathogens. They carry multiple resistance determinants including carbapenemases, ESBLs, and efflux pump genes. Conjugative plasmids spread resistance between species in hospital environments.",
        "category": "resistance_mechanism",
        "pathogen": "eskape"
    },
    {
        "id": "q027",
        "question": "What is the significance of biofilm formation in ESKAPE pathogen infections?",
        "ground_truth": "Biofilms protect ESKAPE pathogens from antibiotics and host immune responses by creating a physical barrier and reducing metabolic activity. Biofilm-embedded bacteria can be 100-1000x more resistant to antibiotics than planktonic cells. Medical device-associated infections are frequently biofilm-related.",
        "category": "resistance_mechanism",
        "pathogen": "eskape"
    },
    {
        "id": "q028",
        "question": "How does mcr-1 mediate colistin resistance and what is its significance?",
        "ground_truth": "mcr-1 encodes a phosphoethanolamine transferase that modifies lipid A in the bacterial outer membrane, reducing colistin binding. It is plasmid-encoded, enabling horizontal transfer. Its discovery in 2015 raised concerns about loss of colistin as a last-resort antibiotic.",
        "category": "gene_function",
        "pathogen": "eskape"
    },
    {
        "id": "q029",
        "question": "What infection control measures reduce ESKAPE pathogen transmission in hospitals?",
        "ground_truth": "Contact precautions, hand hygiene, environmental cleaning, and patient cohorting are key measures. Active surveillance cultures help identify colonised patients. Antimicrobial stewardship programmes reduce selective pressure for resistance.",
        "category": "epidemiology",
        "pathogen": "eskape"
    },
    {
        "id": "q030",
        "question": "What novel antibiotics are in development against ESKAPE pathogens?",
        "ground_truth": "Cefiderocol (a siderophore cephalosporin), imipenem-cilastatin-relebactam, and aztreonam-avibactam are recently approved or late-stage agents. Phage therapy and antimicrobial peptides are being investigated. Novel beta-lactamase inhibitor combinations are a major development focus.",
        "category": "treatment",
        "pathogen": "eskape"
    },
]


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(EVAL_DATASET, f, indent=2, ensure_ascii=False)

    print(f"✅  Saved {len(EVAL_DATASET)} Q&A pairs → {OUTPUT_PATH}")

    # Summary
    from collections import Counter
    cats = Counter(q["category"] for q in EVAL_DATASET)
    pats = Counter(q["pathogen"] for q in EVAL_DATASET)
    print("\nBy category:")
    for cat, n in cats.most_common():
        print(f"  {cat:<25} {n}")
    print("\nBy pathogen:")
    for pat, n in pats.most_common():
        print(f"  {pat:<30} {n}")


if __name__ == "__main__":
    main()