from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

# 1. Load PDF
pdf_path = "data/documents/sample_company_knowledge_base.pdf"

loader = PyPDFLoader(pdf_path)
documents = loader.load()

print("Number of pages:", len(documents))

# 2. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Number of chunks:", len(chunks))

# 3. Create local embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Store documents in ChromaDB
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("Documents stored in ChromaDB!")

# 5. Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)

# 6. Create local LLM
llm = OllamaLLM(
    model="llama3.2:3b"
)

# 7. Ask a question
question = "How many paid leaves do employees get?"

# 8. Retrieve relevant documents
results = retriever.invoke(question)

# 9. Combine retrieved documents
context = "\n\n".join(
    document.page_content
    for document in results
)

# 10. Create prompt
prompt = f"""
You are an AI assistant for NovaTech Solutions.

Answer the user's question using ONLY the information provided
in the context below.

If the answer is not present in the context, say:
"I don't know based on the available documents."

Context:
{context}

Question:
{question}

Answer:
"""

# 11. Generate answer
answer = llm.invoke(prompt)

print("\n==============================")
print("QUESTION:")
print(question)

print("\nANSWER:")
print(answer)

print("\nSOURCES:")
for document in results:
    print("Page:", document.metadata.get("page"))