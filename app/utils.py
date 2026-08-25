import os
import glob
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DOCUMENTS_FOLDER = os.path.join(
    BASE_DIR,
    "data",
    "documents"
)

CHROMA_PATH = os.path.join(
    BASE_DIR,
    "chroma_db"
)

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


# ============================================================
# LOAD EMBEDDINGS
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
# CREATE CHROMADB FROM PDF DOCUMENTS
# ============================================================

def create_vectorstore():

    if not os.path.exists(DOCUMENTS_FOLDER):

        raise FileNotFoundError(
            "The data/documents folder does not exist."
        )


    pdf_files = glob.glob(
        os.path.join(
            DOCUMENTS_FOLDER,
            "*.pdf"
        )
    )


    if not pdf_files:

        raise FileNotFoundError(
            "No PDF documents were found in "
            "data/documents."
        )


    all_documents = []


    # --------------------------------------------------------
    # Load PDFs
    # --------------------------------------------------------

    for pdf_file in pdf_files:

        try:

            loader = PyPDFLoader(
                pdf_file
            )

            documents = loader.load()

        except Exception as e:

            raise RuntimeError(
                f"Unable to read PDF: "
                f"{os.path.basename(pdf_file)}"
            ) from e


        for document in documents:

            document.metadata[
                "source_file"
            ] = os.path.basename(pdf_file)


        all_documents.extend(
            documents
        )


    if not all_documents:

        raise RuntimeError(
            "No readable PDF pages were found."
        )


    # --------------------------------------------------------
    # Split documents
    # --------------------------------------------------------

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100
    )


    chunks = text_splitter.split_documents(
        all_documents
    )


    if not chunks:

        raise RuntimeError(
            "No readable text chunks were created."
        )


    # --------------------------------------------------------
    # Create embeddings
    # --------------------------------------------------------

    embeddings = load_embeddings()


    # --------------------------------------------------------
    # Create ChromaDB
    # --------------------------------------------------------

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )


    return vectorstore


# ============================================================
# LOAD OR CREATE CHROMADB
# ============================================================

def load_vectorstore():

    try:

        embeddings = load_embeddings()


        # ----------------------------------------------------
        # If ChromaDB does not exist, create it automatically
        # ----------------------------------------------------

        if not os.path.exists(CHROMA_PATH):

            return create_vectorstore()


        # ----------------------------------------------------
        # Load existing ChromaDB
        # ----------------------------------------------------

        vectorstore = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings
        )


        # ----------------------------------------------------
        # Make sure database contains documents
        # ----------------------------------------------------

        try:

            count = vectorstore._collection.count()

        except Exception:

            count = 0


        if count == 0:

            return create_vectorstore()


        return vectorstore


    except FileNotFoundError:

        raise


    except Exception as e:

        raise RuntimeError(
            "Unable to load or create ChromaDB."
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


                if (
                    source_file.lower()
                    ==
                    filename.lower()
                ):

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
            "The uploaded PDF does not have a valid filename."
        )


    if not filename.lower().endswith(".pdf"):

        raise ValueError(
            "Only PDF files are supported."
        )


    # --------------------------------------------------------
    # Read file
    # --------------------------------------------------------

    file_bytes = uploaded_file.getvalue()


    if not file_bytes:

        raise ValueError(
            "The uploaded PDF is empty."
        )


    # --------------------------------------------------------
    # Check duplicate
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


        if not documents:

            raise ValueError(
                "The PDF does not contain readable pages."
            )


        # ----------------------------------------------------
        # Add filename metadata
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

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=100
        )


        chunks = text_splitter.split_documents(
            documents
        )


        if not chunks:

            raise ValueError(
                "The PDF could not be divided into readable text chunks."
            )


        # ----------------------------------------------------
        # Load embeddings
        # ----------------------------------------------------

        embeddings = load_embeddings()


        # ----------------------------------------------------
        # Load or create ChromaDB
        # ----------------------------------------------------

        if not os.path.exists(CHROMA_PATH):

            vectorstore = create_vectorstore()

        else:

            vectorstore = Chroma(
                persist_directory=CHROMA_PATH,
                embedding_function=embeddings
            )


        # ----------------------------------------------------
        # Add uploaded document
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


        return {
            "filename": filename,
            "pages": len(documents),
            "chunks": len(chunks)
        }


    finally:

        # ----------------------------------------------------
        # Remove temporary file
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