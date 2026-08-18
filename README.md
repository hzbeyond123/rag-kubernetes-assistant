# RAG-based Kubernetes Troubleshooting Assistant

A local Retrieval-Augmented Generation (RAG) system for answering Kubernetes troubleshooting questions using technical documentation.

## Architecture

User Question
        |
        v
Sentence Transformers
        |
        v
ChromaDB Vector Search
        |
        v
Distance Filtering
        |
        v
CrossEncoder Reranking
        |
        v
Top-K Relevant Chunks
        |
        v
Llama 3.2 via Ollama
        |
        v
Answer + Sources

## Technologies

- Python 3.12
- Sentence Transformers
- all-MiniLM-L6-v2
- ChromaDB
- Ollama
- Llama 3.2
- CrossEncoder
- PyPDF

## Features

- Document ingestion
- Text chunking
- 384-dimensional embeddings
- Persistent vector database
- Metadata tracking
- Top-K semantic retrieval
- Distance threshold filtering
- CrossEncoder reranking
- Local LLM generation
- Source attribution

## Project Structure

```text
rag-kubernetes-assistant/
├── docs/
├── ingest.py
├── ingest_chunk.py
├── check_db.py
├── check_metadata.py
├── test_embedding.py
├── test_reranker.py
├── rag.py
├── rag_llm.py
├── requirements.txt
├── .gitignore
└── README.md