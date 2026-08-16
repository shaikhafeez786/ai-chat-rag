import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ============================================================
# CONFIGURATION
# ============================================================

CHROMA_PATH = "./chroma_db"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

def load_embeddings():

    try:

        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

    except Exception as e:

        raise RuntimeError(
            "Unable to load the Hugging Face embedding model. "
            "Please check your internet connection and try again."
        ) from e


# ============================================================
# LOAD CHROMADB
# ============================================================

def load_vectorstore():

    if not os.path.exists(CHROMA_PATH):

        raise FileNotFoundError(
            "ChromaDB does not exist. "
            "Please run `python app\\ingest.py` first."
        )

    try:

        embeddings = load_embeddings()

        vectorstore = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings
        )

        return vectorstore

    except Exception as e:

        raise RuntimeError(
            "Unable to load ChromaDB. "
            "The database may be missing or corrupted."
        ) from e


# ============================================================
# CHECK DUPLICATE DOCUMENT
# ============================================================

def document_exists(filename):

    if not os.path.exists(CHROMA_PATH):

        return False

    try:

        vectorstore = load_vectorstore()

        results = vectorstore.get(
            include=["metadatas"]
        )

        metadatas = results.get(
            "metadatas",
            []
        )

        for metadata in metadatas:

            if not metadata:

                continue

            source_file = metadata.get(
                "source_file"
            )

            if not source_file:

                source_file = metadata.get(
                    "source"
                )

            if source_file:

                source_file = (
                    source_file
                    .replace("\\", "/")
                    .split("/")[-1]
                )

                if source_file.lower() == filename.lower():

                    return True

        return False

    except Exception as e:

        raise RuntimeError(
            "Unable to check whether the document already exists."
        ) from e


# ============================================================
# PROCESS UPLOADED PDF
# ============================================================

def process_uploaded_pdf(uploaded_file):

    # --------------------------------------------------------
    # Validate uploaded file
    # --------------------------------------------------------

    if uploaded_file is None:

        raise ValueError(
            "Please select a PDF file."
        )


    filename = uploaded_file.name.strip()


    if not filename:

        raise ValueError(
            "The uploaded file does not have a valid filename."
        )


    # --------------------------------------------------------
    # Check file extension
    # --------------------------------------------------------

    if not filename.lower().endswith(".pdf"):

        raise ValueError(
            "Only PDF files are supported."
        )


    # --------------------------------------------------------
    # Check file size
    # --------------------------------------------------------

    file_bytes = uploaded_file.getvalue()


    if not file_bytes:

        raise ValueError(
            "The uploaded PDF is empty."
        )


    # --------------------------------------------------------
    # Prevent duplicate documents
    # --------------------------------------------------------

    if document_exists(filename):

        raise ValueError(
            f"'{filename}' has already been added "
            "to the knowledge base."
        )


    temp_pdf_path = None


    try:

        # ----------------------------------------------------
        # Create temporary PDF
        # ----------------------------------------------------

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(
                file_bytes
            )

            temp_pdf_path = temp_file.name


        # ----------------------------------------------------
        # Load PDF
        # ----------------------------------------------------

        try:

            loader = PyPDFLoader(
                temp_pdf_path
            )

            documents = loader.load()

        except Exception as e:

            raise ValueError(
                "Unable to read this PDF. "
                "The file may be corrupted, password-protected, "
                "or unsupported."
            ) from e


        # ----------------------------------------------------
        # Check pages
        # ----------------------------------------------------

        if not documents:

            raise ValueError(
                "The PDF does not contain any readable pages."
            )


        # ----------------------------------------------------
        # Add original filename
        # ----------------------------------------------------

        for document in documents:

            document.metadata[
                "source_file"
            ] = filename


        # ----------------------------------------------------
        # Check extracted text
        # ----------------------------------------------------

        total_text = "\n".join(
            document.page_content.strip()
            for document in documents
            if document.page_content
        )


        if not total_text.strip():

            raise ValueError(
                "No readable text was found in this PDF. "
                "Scanned/image-only PDFs are not supported yet."
            )


        # ----------------------------------------------------
        # Split into chunks
        # ----------------------------------------------------

        text_splitter = (
            RecursiveCharacterTextSplitter(
                chunk_size=700,
                chunk_overlap=100
            )
        )


        chunks = text_splitter.split_documents(
            documents
        )


        # ----------------------------------------------------
        # Check chunks
        # ----------------------------------------------------

        if not chunks:

            raise ValueError(
                "The PDF could not be divided into readable text chunks."
            )


        # ----------------------------------------------------
        # Load embeddings
        # ----------------------------------------------------

        embeddings = load_embeddings()


        # ----------------------------------------------------
        # Check ChromaDB
        # ----------------------------------------------------

        if not os.path.exists(CHROMA_PATH):

            raise FileNotFoundError(
                "ChromaDB does not exist. "
                "Run `python app\\ingest.py` before uploading "
                "additional documents."
            )


        # ----------------------------------------------------
        # Load existing ChromaDB
        # ----------------------------------------------------

        try:

            vectorstore = Chroma(
                persist_directory=CHROMA_PATH,
                embedding_function=embeddings
            )

        except Exception as e:

            raise RuntimeError(
                "Unable to open ChromaDB."
            ) from e


        # ----------------------------------------------------
        # Add documents to ChromaDB
        # ----------------------------------------------------

        try:

            vectorstore.add_documents(
                documents=chunks
            )

        except Exception as e:

            raise RuntimeError(
                "The document was read successfully, "
                "but it could not be added to ChromaDB."
            ) from e


        # ----------------------------------------------------
        # Return processing information
        # ----------------------------------------------------

        return {
            "filename": filename,
            "pages": len(documents),
            "chunks": len(chunks)
        }


    finally:

        # ----------------------------------------------------
        # Always remove temporary PDF
        # ----------------------------------------------------

        if (
            temp_pdf_path
            and
            os.path.exists(temp_pdf_path)
        ):

            try:

                os.remove(
                    temp_pdf_path
                )

            except OSError:

                pass