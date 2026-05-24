
import sys
import json
import logging
import requests
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval.hybrid_retriever import HybridRetriever
from rag.prompt_templates import (
    SYSTEM_PROMPT,
    build_user_prompt,
    extract_entities_from_chunks,
)


OLLAMA_URL   = "http://localhost:11434/api/chat"
MODEL_NAME   = "mistral"       
TOP_K        = 5               
TEMPERATURE  = 0.1             
MAX_TOKENS   = 1024            

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


class RAGPipeline:
   

    def __init__(self, top_k: int = TOP_K):
        log.info("Initialising RAG pipeline...")
        self.retriever = HybridRetriever(top_k=top_k, fetch_k=top_k * 2)
        self._check_ollama()
        log.info("RAG pipeline ready.")

    def _check_ollama(self):
        
        try:
            resp = requests.get("http://localhost:11434/api/tags", timeout=5)
            models = [m["name"] for m in resp.json().get("models", [])]
            log.info("Ollama running. Available models: %s", models)
            if not any(MODEL_NAME in m for m in models):
                log.warning(
                    "Model '%s' not found in Ollama.\n"
                )
        except requests.exceptions.ConnectionError:
            log.error(
                "Ollama is not running!\n"
                
            )
            raise

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        
        payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system",  "content": system_prompt},
                {"role": "user",    "content": user_prompt},
            ],
            "options": {
                "temperature": TEMPERATURE,
                "num_predict": MAX_TOKENS,
            },
            "stream": False,    
        }

        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=300)
            resp.raise_for_status()
            data = resp.json()
            return data["message"]["content"].strip()

        except requests.exceptions.Timeout:
            log.error("LLM request timed out after 300s — model may be too slow on CPU.")
            return "Error: LLM request timed out. Try a smaller model or reduce MAX_TOKENS."
        except Exception as e:
            log.error("LLM call failed: %s", e)
            return f"Error: {e}"

    def ask(self, question: str) -> dict:
        
        log.info("Question: %s", question)

        # ── Step 1: Retrieve ──────────────────────────────────────────────────
        chunks = self.retriever.retrieve(question)
        log.info("Retrieved %d chunks", len(chunks))

        if not chunks:
            return {
                "question": question,
                "answer":   "No relevant abstracts found for this question.",
                "sources":  [],
                "entities": {"drugs": [], "pathogens": [], "genes": []},
                "chunks":   [],
            }

        # ── Step 2: Build prompt ──────────────────────────────────────────────
        user_prompt = build_user_prompt(question, chunks)

        # ── Step 3: Generate answer ───────────────────────────────────────────
        log.info("Sending to LLM (%s)...", MODEL_NAME)
        answer = self._call_llm(SYSTEM_PROMPT, user_prompt)
        log.info("Answer received (%d chars)", len(answer))

        # ── Step 4: Extract metadata ──────────────────────────────────────────
        sources  = list(dict.fromkeys(        
            c.title for c in chunks if c.title
        ))
        entities = extract_entities_from_chunks(chunks)

        return {
            "question": question,
            "answer":   answer,
            "sources":  sources,
            "entities": entities,
            "chunks":   chunks,   
        }


# ── CLI test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pipeline = RAGPipeline(top_k=5)

    test_questions = [
        "Which drugs still work against carbapenem-resistant Klebsiella pneumoniae?",
        "What resistance mechanisms does Pseudomonas aeruginosa use against fluoroquinolones?",
        "How does the KPC enzyme confer carbapenem resistance?",
    ]

    for question in test_questions:
        print(f"\n{'='*70}")
        result = pipeline.ask(question)

        print(f"Q: {result['question']}")
        print(f"\nANSWER:\n{result['answer']}")

        print(f"\nSOURCES ({len(result['sources'])}):")
        for i, src in enumerate(result["sources"], 1):
            print(f"  [{i}] {src}")

        print(f"\nENTITIES:")
        print(f"  Drugs:     {result['entities']['drugs'][:5]}")
        print(f"  Pathogens: {result['entities']['pathogens'][:5]}")
        print(f"  Genes:     {result['entities']['genes'][:5]}")