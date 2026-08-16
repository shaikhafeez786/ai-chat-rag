\# 🤖 AI Chat RAG Assistant



An AI-powered Retrieval-Augmented Generation (RAG) chatbot that answers questions from company PDF documents.



\## 🚀 Features



\- Multi-PDF document ingestion

\- PDF upload through Streamlit

\- Hugging Face embeddings

\- ChromaDB vector database

\- Semantic document retrieval

\- Ollama with Llama 3.2

\- Source and page references

\- Duplicate document detection

\- Error handling

\- Unknown-answer protection

\- Interactive Streamlit chat interface

\- Conversation-aware follow-up questions



\## 🛠️ Tech Stack



\- Python

\- LangChain

\- ChromaDB

\- Hugging Face Sentence Transformers

\- Ollama

\- Llama 3.2 3B

\- Streamlit

\- PyPDF



\## 🏗️ RAG Architecture



```text

PDF Documents

&#x20;     ↓

PDF Text Extraction

&#x20;     ↓

Text Chunking

&#x20;     ↓

Hugging Face Embeddings

&#x20;     ↓

ChromaDB

&#x20;     ↓

User Question

&#x20;     ↓

Similarity Search

&#x20;     ↓

Relevant Context

&#x20;     ↓

Llama 3.2

&#x20;     ↓

Answer + Sources

&#x20;     ↓

Streamlit UI









\## 📁 Project Structure



```text

ai-chat-rag/

│

├── app/

│   ├── \_\_init\_\_.py

│   ├── chat.py

│   ├── ingest.py

│   ├── main.py

│   └── utils.py

│

├── data/

│   └── documents/

│       ├── company\_profile.pdf

│       ├── employee\_benefits.pdf

│       ├── hr\_policy.pdf

│       ├── products\_and\_services.pdf

│       ├── recruitment\_policy.pdf

│       └── sample\_company\_knowledge\_base.pdf

│

├── requirements.txt

├── .gitignore

└── README.md


## 🖥️ Application Screenshots

### AI Chat Interface

![AI Chat RAG Assistant](screenshots/chat-interface.png)

### Welcome Screen

![AI Chat RAG Welcome Screen](screenshots/welcome-screen.png)

