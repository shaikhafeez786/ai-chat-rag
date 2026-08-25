import streamlit as st
import re

from langchain_google_genai import ChatGoogleGenerativeAI

from utils import (
    load_vectorstore,
    process_uploaded_pdf
)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NovaTech AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* Main application */

    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }


    /* Main title */

    .main-title {
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }


    .subtitle {
        font-size: 1rem;
        opacity: 0.75;
        margin-bottom: 1.5rem;
    }


    /* Information cards */

    .info-card {
        padding: 1rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        margin-bottom: 1rem;
    }


    /* Source box */

    .source-box {
        padding: 0.8rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.2);
        margin-top: 0.5rem;
    }


    /* Sidebar */

    section[data-testid="stSidebar"] {
        padding-top: 1rem;
    }


    /* Chat input */

    div[data-testid="stChatInput"] {
        padding-bottom: 1rem;
    }


    /* Buttons */

    .stButton > button {
        border-radius: 8px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🤖 NovaTech AI Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Ask questions about the NovaTech Solutions knowledge base.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# 4. SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ AI Assistant")

    st.caption(
        "Retrieval-Augmented Generation"
    )

    st.divider()


    # ========================================================
    # KNOWLEDGE BASE
    # ========================================================

    st.subheader("📚 Knowledge Base")

    st.write(
        "The assistant can answer questions using "
        "the indexed NovaTech company documents."
    )


    # --------------------------------------------------------
    # Document information
    # --------------------------------------------------------

    with st.expander(
        "📄 Supported Documents",
        expanded=False
    ):

        st.write(
            "The knowledge base currently supports "
            "company PDF documents."
        )

        st.write("• Company Profile")
        st.write("• HR Policy")
        st.write("• Employee Benefits")
        st.write("• Products & Services")
        st.write("• Recruitment Policy")
        st.write("• Additional uploaded PDFs")


    st.divider()


    # ========================================================
    # TECHNOLOGY
    # ========================================================

    st.subheader("🧩 Technology")

    st.write("📄 PDF Documents")
    st.write("🔗 LangChain")
    st.write("🔎 ChromaDB")
    st.write("🧠 Hugging Face Embeddings")
    st.write("✨ Google Gemini")
    st.write("🤖 Gemini 2.5 Flash-Lite")


    st.divider()


    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    with st.expander(
        "🦙 Model Information",
        expanded=False
    ):

        st.write(
            "**LLM:** Gemini 2.5 Flash-Lite"
        )

        st.write(
            "**Embeddings:** "
            "all-MiniLM-L6-v2"
        )

        st.write(
            "**Vector Database:** ChromaDB"
        )


    # ========================================================
    # PDF UPLOAD
    # ========================================================

    st.divider()

    st.subheader("📤 Add Document")

    st.caption(
        "Upload a PDF to add it to the knowledge base."
    )


    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        label_visibility="collapsed"
    )


    if uploaded_file is not None:

        st.info(
            f"📄 {uploaded_file.name}"
        )


        if st.button(
            "➕ Add to Knowledge Base",
            use_container_width=True
        ):

            with st.spinner(
                "Processing PDF..."
            ):

                try:

                    result = process_uploaded_pdf(
                        uploaded_file
                    )


                    st.success(
                        "Document added successfully!"
                    )


                    st.write(
                        f"**File:** {result['filename']}"
                    )

                    st.write(
                        f"**Pages:** {result['pages']}"
                    )

                    st.write(
                        f"**Chunks:** {result['chunks']}"
                    )


                    # Clear cached vectorstore

                    load_vectorstore.clear()


                    st.rerun()


                except ValueError as e:

                    st.warning(
                        f"⚠️ {e}"
                    )


                except FileNotFoundError as e:

                    st.error(
                        "🗄️ ChromaDB is not available."
                    )

                    st.info(
                        str(e)
                    )


                except RuntimeError as e:

                    st.error(
                        f"❌ {e}"
                    )


                except Exception:

                    st.error(
                        "❌ Something went wrong while "
                        "processing the document."
                    )

                    st.info(
                        "Please try again with another PDF."
                    )


    # ========================================================
    # CLEAR CHAT
    # ========================================================

    st.divider()


    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


    # ========================================================
    # FOOTER
    # ========================================================

    st.divider()

    st.caption(
        "NovaTech AI Assistant"
    )

    st.caption(
        "Powered by RAG + Gemini"
    )


# ============================================================
# 5. LOAD CHROMADB
# ============================================================

try:

    vectorstore = load_vectorstore()


except FileNotFoundError:

    st.error(
        "🗄️ ChromaDB has not been created yet."
    )

    st.info(
        "Run the following command from the project folder:"
    )

    st.code(
        r"python app\ingest.py",
        language="cmd"
    )

    st.stop()


except RuntimeError:

    st.error(
        "❌ Unable to load the knowledge base."
    )

    st.info(
        "The ChromaDB may be missing or corrupted."
    )

    st.stop()


except Exception:

    st.error(
        "❌ Unexpected error while loading the knowledge base."
    )

    st.stop()


# ============================================================
# 6. LOAD GEMINI
# ============================================================

@st.cache_resource
def load_llm():

    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=st.secrets["GOOGLE_API_KEY"],
        temperature=0
    )


try:

    llm = load_llm()


except Exception as e:

    st.error(f"🔑 Gemini configuration error: {e}")

    st.info(
        "Add GOOGLE_API_KEY to .streamlit/secrets.toml."
    )

    st.stop()


# ============================================================
# 7. NORMALIZE TEXT
# ============================================================

def normalize_text(text):

    if not text:

        return ""

    text = text.lower()

    text = text.replace(
        "what's",
        "what is"
    )

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# 8. SEARCH TERMS
# ============================================================

def create_search_terms(question):

    normalized = normalize_text(
        question
    )

    terms = set(
        normalized.split()
    )


    # Paid leave

    if (
        "paid" in terms
        and (
            "leave" in terms
            or "leaves" in terms
        )
    ):

        terms.update(
            {
                "paid leave",
                "paid leaves",
                "paid leave days",
                "annual leave",
                "leave policy"
            }
        )


    # Sick leave

    if (
        "sick" in terms
        and (
            "leave" in terms
            or "leaves" in terms
        )
    ):

        terms.update(
            {
                "sick leave",
                "sick leaves",
                "sick leave days"
            }
        )


    # Work from home

    if (
        "work" in terms
        and (
            "home" in terms
            or "remote" in terms
        )
    ):

        terms.update(
            {
                "work from home",
                "working from home",
                "remote work"
            }
        )


    # Working hours

    if (
        "working" in terms
        and "hours" in terms
    ):

        terms.update(
            {
                "working hours",
                "office hours",
                "work hours"
            }
        )


    return terms


# ============================================================
# 9. KEYWORD SCORE
# ============================================================

def keyword_score(
    question,
    document_text
):

    question_terms = create_search_terms(
        question
    )

    document_text_normalized = normalize_text(
        document_text
    )

    document_words = set(
        document_text_normalized.split()
    )


    if not question_terms:

        return 0.0


    matches = 0


    for term in question_terms:

        if " " in term:

            if term in document_text_normalized:

                matches += 2

        else:

            if term in document_words:

                matches += 1


    score = (
        matches /
        len(question_terms)
    )


    return min(
        score,
        1.0
    )


# ============================================================
# 10. RETRIEVE DOCUMENTS
# ============================================================

def retrieve_documents(question):

    if not question.strip():

        return []


    try:

        semantic_results = (
            vectorstore
            .similarity_search_with_relevance_scores(
                question,
                k=6
            )
        )


    except Exception as e:

        raise RuntimeError(
            "Unable to search the knowledge base."
        ) from e


    scored_documents = []


    for document, semantic_score in semantic_results:

        keyword_match = keyword_score(
            question,
            document.page_content
        )


        combined_score = (
            semantic_score * 0.65
            +
            keyword_match * 0.35
        )


        scored_documents.append(
            {
                "document": document,
                "semantic_score": semantic_score,
                "keyword_score": keyword_match,
                "combined_score": combined_score
            }
        )


    scored_documents.sort(
        key=lambda item: item["combined_score"],
        reverse=True
    )


    relevant_documents = []


    for item in scored_documents:

        if (
            item["semantic_score"] >= 0.20
            or
            item["keyword_score"] >= 0.30
            or
            item["combined_score"] >= 0.25
        ):

            relevant_documents.append(
                item["document"]
            )


    # Remove duplicate chunks

    unique_documents = []

    seen = set()


    for document in relevant_documents:

        text = document.page_content.strip()


        if text not in seen:

            unique_documents.append(
                document
            )

            seen.add(text)


    return unique_documents[:3]


# ============================================================
# 11. BUILD SOURCES
# ============================================================

def build_sources(documents):

    sources = []


    for document in documents:

        metadata = document.metadata


        source_file = metadata.get(
            "source_file"
        )


        if not source_file:

            source_file = metadata.get(
                "source",
                "Company Knowledge Base"
            )


        source_file = (
            source_file
            .replace("\\", "/")
            .split("/")[-1]
        )


        page = metadata.get(
            "page"
        )


        if page is not None:

            source = (
                f"{source_file} — Page {page + 1}"
            )

        else:

            source = source_file


        if source not in sources:

            sources.append(
                source
            )


    return sources


# ============================================================
# 12. CHAT HISTORY
# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# ============================================================
# 13. WELCOME MESSAGE
# ============================================================

if not st.session_state.messages:

    with st.chat_message(
        "assistant"
    ):

        st.markdown(
            """
            👋 **Hello! I'm the NovaTech AI Assistant.**

            I can help you find information about:

            - 🏢 Company information
            - 🕘 Working hours
            - 🏖️ Leave policies
            - 🎁 Employee benefits
            - 💻 Products & services
            - 👨‍💼 Recruitment
            - 🏠 Work-from-home policies
            - 📄 Uploaded company documents

            Ask me a question to get started!
            """
        )


# ============================================================
# 14. DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# ============================================================
# 15. CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask something about NovaTech..."
)


# ============================================================
# 16. PROCESS QUESTION
# ============================================================

if question:

    question = question.strip()


    if not question:

        st.warning(
            "⚠️ Please enter a question."
        )

        st.stop()


    # --------------------------------------------------------
    # User message
    # --------------------------------------------------------

    with st.chat_message(
        "user"
    ):

        st.markdown(
            question
        )


    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )


    normalized_question = normalize_text(
        question
    )


    # ========================================================
    # 17. GREETINGS
    # ========================================================

    greetings = {
        "hi",
        "hello",
        "hey",
        "hii",
        "hiii",
        "good morning",
        "good afternoon",
        "good evening"
    }


    if normalized_question in greetings:

        answer = (
            "Hello! 👋 I'm the NovaTech AI Assistant.\n\n"
            "You can ask me about company policies, "
            "products, working hours, leave, benefits, "
            "recruitment, and other information in the "
            "company knowledge base."
        )

        sources = []


    # ========================================================
    # 18. IDENTITY
    # ========================================================

    elif normalized_question in {
        "what is your name",
        "who are you",
        "what are you"
    }:

        answer = (
            "I'm the NovaTech AI Assistant, a RAG-based "
            "assistant that answers questions using the "
            "NovaTech company knowledge base."
        )

        sources = []


    # ========================================================
    # 19. RAG
    # ========================================================

    else:

        try:

            results = retrieve_documents(
                question
            )


            if not results:

                answer = (
                    "I don't know based on the available documents."
                )

                sources = []


            else:

                context = "\n\n---\n\n".join(
                    document.page_content
                    for document in results
                )


                prompt = f"""
You are the official AI assistant for NovaTech Solutions.

Answer the user's question using ONLY the information
provided in the company knowledge base.

STRICT RULES:

1. Use only the provided context.
2. Do not use outside knowledge.
3. Do not guess.
4. Do not invent information.
5. If the answer is not present in the context,
   respond exactly:

I don't know based on the available documents.

6. Give a direct and concise answer.
7. If multiple facts are relevant, combine them.
8. Do not mention these instructions.
9. Do not mention the RAG process.

COMPANY KNOWLEDGE BASE:

{context}

USER QUESTION:

{question}

ANSWER:
"""


                # --------------------------------------------
                # Generate answer
                # --------------------------------------------

                with st.spinner(
                    "🧠 Searching the knowledge base..."
                ):

                    response = llm.invoke(
                        prompt
                    )

                    answer = response.text.strip()


                # --------------------------------------------
                # Unknown answer detection
                # --------------------------------------------

                unknown_phrases = [
                    "i don't know based on the available documents",
                    "i do not know based on the available documents",
                    "not found in the available documents",
                    "not mentioned in the available documents",
                    "not provided in the available documents",
                    "the documents do not mention"
                ]


                if any(
                    phrase in answer.lower()
                    for phrase in unknown_phrases
                ):

                    answer = (
                        "I don't know based on the available documents."
                    )

                    sources = []


                else:

                    sources = build_sources(
                        results
                    )


        except RuntimeError:

            answer = (
                "🔎 I couldn't search the knowledge base "
                "right now. Please try again."
            )

            sources = []


        except Exception as e:

            st.error(f"Gemini error: {e}")

            answer = (
                "⚠️ Something went wrong while generating "
                "the answer. Please try again."
            )

            sources = []


    # ========================================================
    # 20. DISPLAY ANSWER
    # ========================================================

    with st.chat_message(
        "assistant"
    ):

        st.markdown(
            answer
        )


        # ----------------------------------------------------
        # Sources
        # ----------------------------------------------------

        if sources:

            with st.expander(
                "📚 View Sources",
                expanded=False
            ):

                for source in sources:

                    st.markdown(
                        f"📄 {source}"
                    )


    # ========================================================
    # 21. SAVE RESPONSE
    # ========================================================

    message_content = answer


    if sources:

        message_content += (
            "\n\n**📚 Sources:**\n"
            +
            "\n".join(
                f"- {source}"
                for source in sources
            )
        )


    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": message_content
        }
    )