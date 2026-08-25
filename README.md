# 🤖 AI Chat RAG Assistant

An AI-powered Retrieval-Augmented Generation (RAG) chatbot that answers questions from company PDF documents.

## 🚀 Features

- Multi-PDF document ingestion
- PDF upload through Streamlit
- Hugging Face embeddings
- ChromaDB vector database
- Semantic document retrieval
- Google Gemini integration
- Source and page references
- Duplicate document detection
- Error handling
- Unknown-answer protection
- Interactive Streamlit chat interface
- Conversation-aware follow-up questions

## 🛠️ Tech Stack

- Python
- LangChain
- ChromaDB
- Hugging Face Sentence Transformers
- Google Gemini
- Streamlit
- PyPDF

## 🏗️ RAG Architecture

```text
PDF Documents
      ↓
PDF Text Extraction
      ↓
Text Chunking
      ↓
Hugging Face Embeddings
      ↓
ChromaDB
      ↓
User Question
      ↓
Similarity Search
      ↓
Relevant Context
      ↓
Google Gemini
      ↓
Answer + Sources
      ↓
Streamlit UI