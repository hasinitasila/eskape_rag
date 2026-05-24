# ESKAPE Pathogen RAG System

A literature-grounded question answering system for antibiotic 
resistance research, built on 5,000+ PubMed abstracts.

## What it does
Type a question about ESKAPE pathogens and antibiotic resistance.
Get a grounded answer with cited sources, highlighted drug/pathogen/gene entities.

## Architecture
| Phase | Component | Technology |
|-------|-----------|------------|
| 1 | Data collection | PubMed API, pymed |
| 2 | Named Entity Recognition | scispaCy + BioBERT |
| 3 | Embeddings + Vector Store | MiniLM + ChromaDB + BM25 + TF-IDF |
| 4 | Retrieval | Hybrid (Dense + BM25 + TF-IDF + RRF) |
| 5 | Generation | Mistral 7B via Ollama |
| 6 | UI | Streamlit |
| 7 | Evaluation | ROUGE-L + BERTScore + Precision@K |

## Setup

### 1. Clone the repo
git clone https://github.com/yourusername/eskape-rag.git
cd eskape-rag

### 2. Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

### 3. Install dependencies
pip install -r requirements.txt

### 4. Install scispaCy model
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.3/en_ner_bc5cdr_md-0.5.3.tar.gz

### 5. Install Ollama and pull Mistral
# Download Ollama from https://ollama.com/download
ollama pull mistral

### 6. Run the pipeline 
python data/fetch_pubmed.py
python data/clean_data.py
python data/chunk_data.py
python ner/scispacy_ner.py
python ner/biobert_ner.py
python ner/normalize_entities.py
python embeddings/embed_and_store.py
python embeddings/bm25_index.py
python retrieval/tfidf_retriever.py

### 7. Launch the app
streamlit run app/streamlit_app.py

## NLP Concepts Used
- Named Entity Recognition (scispaCy + BioBERT)
- Text Embeddings (MiniLM sentence transformers)
- TF-IDF and BM25 retrieval
- Semantic search (ChromaDB)
- Hybrid retrieval with Reciprocal Rank Fusion
- Prompt engineering
- RAG (Retrieval Augmented Generation)
- ROUGE-L and BERTScore evaluation
