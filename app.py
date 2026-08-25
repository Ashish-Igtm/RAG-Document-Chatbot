import os
import tempfile
import shutil

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(page_title="RAG Chat with your PDF", page_icon="📄", layout="wide")
st.title("📄 Chat with your PDF")
st.caption("Upload a PDF, let it get embedded into a Chroma vector store, then ask questions about it.")

# --------------------------------------------------------------------------
# Session state defaults
# --------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []          # chat history: list of {"role", "content"}
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "processed_file" not in st.session_state:
    st.session_state.processed_file = None  # name of the PDF currently indexed
if "persist_dir" not in st.session_state:
    st.session_state.persist_dir = None      # temp dir holding this session's Chroma DB

# --------------------------------------------------------------------------
# Cached resources (created once per process)
# --------------------------------------------------------------------------
@st.cache_resource
def get_embedding_model():
    return MistralAIEmbeddings()

@st.cache_resource
def get_llm():
    return ChatMistralAI(model="mistral-small-2603")

embedding_model = get_embedding_model()
llm = get_llm()

# Prompt template (same one as your main.py)
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
""",
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
""",
        ),
    ]
)


def build_vectorstore_from_pdf(uploaded_file) -> Chroma:
    """Save the uploaded PDF to disk, split it, embed it, and store it in a
    fresh Chroma DB scoped to this session."""

    # Clean up any previous session vector store on disk
    if st.session_state.persist_dir and os.path.exists(st.session_state.persist_dir):
        shutil.rmtree(st.session_state.persist_dir, ignore_errors=True)

    # Persist the uploaded PDF to a temp file so PyPDFLoader can read it
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_pdf:
        tmp_pdf.write(uploaded_file.getvalue())
        tmp_pdf_path = tmp_pdf.name

    # Fresh persist directory per uploaded file (avoids mixing documents)
    persist_dir = tempfile.mkdtemp(prefix="chroma_db_")
    st.session_state.persist_dir = persist_dir

    try:
        loader = PyPDFLoader(tmp_pdf_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=persist_dir,
        )
    finally:
        os.remove(tmp_pdf_path)

    return vectorstore


# --------------------------------------------------------------------------
# Sidebar: PDF upload + processing
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Upload a document")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    process_clicked = st.button("Process PDF", type="primary", disabled=uploaded_file is None)

    if process_clicked and uploaded_file is not None:
        with st.spinner("Reading, chunking, and embedding your PDF..."):
            vectorstore = build_vectorstore_from_pdf(uploaded_file)
            retriever = vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
            )
            st.session_state.vectorstore = vectorstore
            st.session_state.retriever = retriever
            st.session_state.processed_file = uploaded_file.name
            st.session_state.messages = []  # reset chat for the new document

        st.success(f"'{uploaded_file.name}' is indexed. You can start chatting!")

    st.divider()
    if st.session_state.processed_file:
        st.markdown(f"**Active document:** {st.session_state.processed_file}")
    else:
        st.info("No document processed yet.")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# --------------------------------------------------------------------------
# Main: chat interface
# --------------------------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

query = st.chat_input("Ask a question about your document...")

if query:
    if st.session_state.retriever is None:
        st.warning("Please upload and process a PDF first (see the sidebar).")
    else:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                docs = st.session_state.retriever.invoke(query)
                context = "\n\n".join(doc.page_content for doc in docs)

                final_prompt = prompt.invoke({"context": context, "question": query})
                response = llm.invoke(final_prompt)

                st.markdown(response.content)

                with st.expander("Sources used"):
                    for i, doc in enumerate(docs, start=1):
                        page = doc.metadata.get("page", "N/A")
                        st.markdown(f"**Chunk {i} (page {page})**")
                        st.text(doc.page_content[:500] + ("..." if len(doc.page_content) > 500 else ""))

        st.session_state.messages.append({"role": "assistant", "content": response.content})