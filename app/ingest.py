import os
import glob
import shutil

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ============================================================
# 1. FOLDERS
# ============================================================

documents_folder = "data/documents"
chroma_path = "./chroma_db"


# ============================================================
# 2. REMOVE OLD CHROMADB
# ============================================================

if os.path.exists(chroma_path):

    print("Removing old ChromaDB...")

    shutil.rmtree(chroma_path)


# ============================================================
# 3. FIND ALL PDF FILES
# ============================================================

pdf_files = glob.glob(
    os.path.join(
        documents_folder,
        "*.pdf"
    )
)


if not pdf_files:

    print("No PDF files found!")

    print(
        f"Please put PDF files inside: "
        f"{documents_folder}"
    )

    exit()


print("\nPDF files found:")

for pdf_file in pdf_files:

    print(
        "-",
        os.path.basename(pdf_file)
    )


# ============================================================
# 4. LOAD ALL PDF DOCUMENTS
# ============================================================

all_documents = []


for pdf_file in pdf_files:

    print("\nLoading:")

    print(
        os.path.basename(pdf_file)
    )


    loader = PyPDFLoader(
        pdf_file
    )

    documents = loader.load()


    # --------------------------------------------------------
    # Add filename metadata
    # --------------------------------------------------------

    for document in documents:

        document.metadata["source_file"] = (
            os.path.basename(pdf_file)
        )


    all_documents.extend(
        documents
    )


print("\nTotal pages loaded:")

print(
    len(all_documents)
)


# ============================================================
# 5. SPLIT DOCUMENTS INTO CHUNKS
# ============================================================

print("\nSplitting documents...")


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100
)


chunks = text_splitter.split_documents(
    all_documents
)


print(
    "Total chunks:",
    len(chunks)
)


# ============================================================
# 6. CREATE EMBEDDINGS
# ============================================================

print("\nLoading embedding model...")


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ============================================================
# 7. CREATE CHROMADB
# ============================================================

print("\nCreating ChromaDB...")


vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=chroma_path
)


# ============================================================
# 8. COMPLETE
# ============================================================

print("\n====================================")

print(
    "MULTI-DOCUMENT INGESTION COMPLETE!"
)

print(
    "Documents:",
    len(pdf_files)
)

print(
    "Pages:",
    len(all_documents)
)

print(
    "Chunks:",
    len(chunks)
)

print(
    "ChromaDB created successfully!"
)

print("====================================")