# PDF RAG Chatbot

A PDF-based Retrieval-Augmented Generation (RAG) chatbot that allows users to upload a PDF and ask questions about its content.

The system retrieves relevant sections from the uploaded document, reranks them based on relevance, and uses Gemini to generate an answer from the retrieved context.

## Features

- Upload PDF documents
- Extract and split PDF text into chunks
- Generate local text embeddings
- Store embeddings using FAISS
- Retrieve relevant document chunks
- Rerank retrieved chunks using CrossEncoder
- Generate answers using Google Gemini
- Show source page numbers
- Display retrieved context
- Maintain chat history
- Streamlit web interface
- Deployed on Streamlit Cloud

## Tech Stack

- Python
- Streamlit
- FAISS
- Sentence Transformers
- CrossEncoder
- Google Gemini API
- PyMuPDF
- NumPy

## RAG Pipeline

PDF Upload  
↓  
Text Extraction  
↓  
Text Chunking  
↓  
Sentence Transformer Embeddings  
↓  
FAISS Vector Search  
↓  
CrossEncoder Reranking  
↓  
Relevant Context  
↓  
Gemini  
↓  
Final Answer

## Project Structure

```text
My-RAG-System/
│
├── app.py
├── query.py
├── ingest.py
├── rag_core.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── data/