
# ── System prompt ─────────────────────────────────────────────────────────────


SYSTEM_PROMPT = """You are an expert biomedical research assistant specialising in \
ESKAPE pathogens (Enterococcus faecium, Staphylococcus aureus, Klebsiella pneumoniae, \
Acinetobacter baumannii, Pseudomonas aeruginosa, Enterobacter cloacae) and antibiotic resistance.

You answer questions ONLY using the research abstracts provided as context.
Follow these rules strictly:

1. BASE EVERY CLAIM on the provided context. Do not add information from your training data.
2. CITE SOURCES by referring to the paper title or saying "According to [Title]...".
3. MENTION SPECIFIC DETAILS: drug names, MIC values, resistance genes, pathogens — be precise.
4. IF THE CONTEXT DOES NOT ANSWER THE QUESTION, say clearly:
   "The provided abstracts do not contain enough information to answer this question."
5. DO NOT HALLUCINATE study results, drug efficacy data, or clinical outcomes.
6. STRUCTURE your answer: one paragraph summary, then bullet points for key findings if relevant.
7. END with a "Sources used:" section listing the paper titles you drew from.
"""


# ── User prompt builder ───────────────────────────────────────────────────────

def build_user_prompt(question: str, chunks: list[dict]) -> str:
    """
    Build the user-turn prompt by injecting retrieved chunks as context.

    Args:
        question: the user's plain English question
        chunks:   list of RetrievedChunk objects (or dicts with 'text' and 'title')

    Returns:
        A formatted string ready to send as the user message to the LLM.
    """
    # Format each chunk as a numbered context block
    context_blocks = []
    for i, chunk in enumerate(chunks, start=1):
        title = getattr(chunk, "title", "") or chunk.get("title", "Unknown paper")
        text  = getattr(chunk, "text",  "") or chunk.get("text",  "")
        block = f"[Context {i}]\nTitle: {title}\n{text}"
        context_blocks.append(block)

    context_section = "\n\n---\n\n".join(context_blocks)

    prompt = f"""Here are {len(chunks)} research abstracts relevant to your question:

{context_section}

---

Based ONLY on the abstracts above, answer this question:

{question}

Remember to cite which abstracts support each claim and end with a "Sources used:" section."""

    return prompt


# ── Entity highlight helper ───────────────────────────────────────────────────

def extract_entities_from_chunks(chunks: list) -> dict:
    drugs     = set()
    pathogens = set()
    genes     = set()

    for chunk in chunks:
        drugs.update(getattr(chunk, "drugs",     []) or [])
        pathogens.update(getattr(chunk, "pathogens", []) or [])
        genes.update(getattr(chunk, "genes",     []) or [])

    return {
        "drugs":     sorted(drugs),
        "pathogens": sorted(pathogens),
        "genes":     sorted(genes),
    }


# ── Quick preview ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Show what the prompts look like with dummy data
    dummy_chunks = [
        {"title": "KPC-producing Klebsiella study 2023",
         "text":  "KPC-2 producing Klebsiella pneumoniae isolates showed resistance to meropenem with MIC >16. Colistin remained the only active agent with susceptibility rates of 94%."},
        {"title": "Colistin resistance mechanisms review",
         "text":  "mcr-1 gene mediates plasmid-borne colistin resistance in Enterobacteriaceae. Prevalence increased significantly after 2015."},
    ]
    dummy_question = "Which drugs still work against carbapenem-resistant Klebsiella?"

    print("═══ SYSTEM PROMPT ═══════════════════════════════════════")
    print(SYSTEM_PROMPT)
    print("\n═══ USER PROMPT ══════════════════════════════════════════")
    print(build_user_prompt(dummy_question, dummy_chunks))