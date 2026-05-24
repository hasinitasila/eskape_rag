
import logging
from pathlib import Path
from dataclasses import dataclass, field
from sentence_transformers import SentenceTransformer
import chromadb

# ── Config ────────────────────────────────────────────────────────────────────
CHROMA_DIR      = Path("embeddings/chroma_store")
COLLECTION_NAME = "eskape_chunks"
EMBED_MODEL     = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_TOP_K   = 5

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
   
    chunk_id:   str
    doc_id:     str
    pubmed_id:  str
    title:      str
    text:       str
    score:      float
    source:     str      
    drugs:      list = field(default_factory=list)
    pathogens:  list = field(default_factory=list)
    genes:      list = field(default_factory=list)


class DenseRetriever:
    

    def __init__(self, top_k: int = DEFAULT_TOP_K):
        self.top_k = top_k
        self._load()

    def _load(self):
        log.info("Loading DenseRetriever...")
        self.model      = SentenceTransformer(EMBED_MODEL)
        client          = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = client.get_collection(COLLECTION_NAME)
        log.info("DenseRetriever ready. Collection has %d chunks.", self.collection.count())

    def retrieve(self, question: str, top_k: int = None) -> list[RetrievedChunk]:
       
        k = top_k or self.top_k

        
        q_vector = self.model.encode([question], convert_to_numpy=True).tolist()

        results = self.collection.query(
            query_embeddings=q_vector,
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            
            score = round(1 - dist, 4)

            chunks.append(RetrievedChunk(
                chunk_id  = meta.get("chunk_id",  ""),
                doc_id    = meta.get("doc_id",    ""),
                pubmed_id = meta.get("pubmed_id", ""),
                title     = meta.get("title",     ""),
                text      = doc,
                score     = score,
                source    = "dense",
                drugs     = [x.strip() for x in meta.get("drugs",     "").split(",") if x.strip()],
                pathogens = [x.strip() for x in meta.get("pathogens", "").split(",") if x.strip()],
                genes     = [x.strip() for x in meta.get("genes",     "").split(",") if x.strip()],
            ))

        return sorted(chunks, key=lambda c: c.score, reverse=True)


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    retriever = DenseRetriever(top_k=5)

    test_questions = [
        "What resistance mechanisms does Pseudomonas aeruginosa use against fluoroquinolones?",
        "Which drugs work against carbapenem-resistant Klebsiella pneumoniae?",
        "What is the role of KPC enzymes in antibiotic resistance?",
    ]

    for question in test_questions:
        print(f"\n{'='*70}")
        print(f"Q: {question}")
        print(f"{'='*70}")
        results = retriever.retrieve(question)
        for i, r in enumerate(results, 1):
            print(f"  [{i}] score={r.score:.4f} | {r.title[:60]}")
            print(f"      {r.text[:150]}...")
            if r.drugs:     print(f"      drugs:     {r.drugs[:3]}")
            if r.pathogens: print(f"      pathogens: {r.pathogens[:3]}")