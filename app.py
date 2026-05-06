import json
import os
import time
from html import escape
from pathlib import Path

import faiss
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PyPDF2 import PdfReader


APP_TITLE = "RAG Chatbot for Document"
INDEX_DIR = Path("faiss_index")
INDEX_FILE = INDEX_DIR / "documents.index"
METADATA_FILE = INDEX_DIR / "chunks.json"
DEFAULT_CHAT_MODEL = "gemini-2.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL_FALLBACKS = (
    "gemini-2.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash",
)
API_RETRY_ATTEMPTS = 2
CHUNK_SIZE = 3500
CHUNK_OVERLAP = 450
MAX_CONTEXT_CHARS = 14000


load_dotenv()


st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)


def configure_theme():
    st.markdown(
        """
        <style>
            :root {
                --app-bg: #090d12;
                --panel: #111821;
                --panel-strong: #161f2a;
                --ink: #eef5f7;
                --muted: #9ba9b7;
                --line: #263342;
                --accent: #2dd4bf;
                --accent-strong: #14b8a6;
                --accent-soft: #123c3a;
                --success-soft: #123623;
                --warning-soft: #3b2f13;
            }

            .stApp {
                background: var(--app-bg);
                color: var(--ink);
            }

            .stApp,
            .stMarkdown,
            .stMarkdown p,
            .stMarkdown li,
            .stCaption,
            label,
            h1,
            h2,
            h3,
            h4,
            h5,
            h6 {
                color: var(--ink);
            }

            [data-testid="stSidebar"] {
                background: #0d131a;
                border-right: 1px solid var(--line);
            }

            [data-testid="stSidebar"] * {
                color: var(--ink);
            }

            .block-container {
                padding-top: 2rem;
                padding-bottom: 2.4rem;
                max-width: 1240px;
            }

            .app-shell {
                display: grid;
                grid-template-columns: minmax(280px, 0.9fr) minmax(420px, 1.1fr);
                gap: 1rem;
                align-items: start;
            }

            .surface {
                background: var(--panel);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 1rem;
                box-shadow: 0 18px 45px rgba(0, 0, 0, 0.25);
            }

            .hero {
                background: #0d131a;
                border-bottom: 1px solid var(--line);
                margin: -2rem calc(50% - 50vw) 1.3rem;
                padding: 1.4rem calc(50vw - 50%) 1.15rem;
            }

            .hero h1 {
                font-size: 3rem;
                line-height: 1.02;
                letter-spacing: 0;
                margin: 0 0 0.45rem;
            }

            .hero p {
                color: var(--muted);
                font-size: 1.02rem;
                line-height: 1.6;
                max-width: 760px;
                margin: 0;
            }

            .metric-row {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 0.75rem;
                margin: 0.9rem 0 1rem;
            }

            .metric {
                background: var(--panel);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 0.8rem;
            }

            .metric span {
                display: block;
                color: var(--muted);
                font-size: 0.78rem;
                margin-bottom: 0.15rem;
            }

            .metric strong {
                font-size: 1.3rem;
                line-height: 1.2;
                color: var(--ink);
            }

            .source-chip {
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                border: 1px solid var(--line);
                background: var(--accent-soft);
                color: #c7fff7;
                border-radius: 999px;
                padding: 0.28rem 0.55rem;
                font-size: 0.82rem;
                margin: 0.15rem 0.2rem 0.15rem 0;
            }

            .muted {
                color: var(--muted);
            }

            div[data-testid="stButton"] > button,
            div[data-testid="stDownloadButton"] > button {
                border-radius: 8px;
                border: 1px solid var(--accent);
                background: var(--accent);
                color: #04110f;
                min-height: 2.8rem;
                font-weight: 650;
            }

            div[data-testid="stButton"] > button:hover,
            div[data-testid="stDownloadButton"] > button:hover {
                border-color: var(--accent-strong);
                background: var(--accent-strong);
                color: #04110f;
            }

            div[data-testid="stFileUploader"] section {
                border-radius: 8px;
                border-color: var(--line);
                background: var(--panel);
            }

            div[data-testid="stFileUploader"] section button,
            div[data-testid="stFileUploader"] section div,
            div[data-testid="stFileUploader"] section span,
            div[data-testid="stFileUploader"] section small {
                color: var(--ink);
            }

            div[data-testid="stTextInput"] input,
            div[data-baseweb="input"] input,
            textarea {
                background: #0c1218;
                border-color: var(--line);
                color: var(--ink);
            }

            div[data-testid="stSlider"] * {
                color: var(--ink);
            }

            [data-testid="stChatMessage"],
            [data-testid="stExpander"] {
                background: var(--panel);
                border: 1px solid var(--line);
                border-radius: 8px;
            }

            [data-testid="stChatInput"] textarea {
                background: #0c1218;
                color: var(--ink);
                border: 1px solid var(--line);
            }

            hr {
                border-color: var(--line);
            }

            @media (max-width: 920px) {
                .app-shell,
                .metric-row {
                    grid-template-columns: 1fr;
                }

                .hero {
                    margin-top: -1rem;
                }

                .hero h1 {
                    font-size: 2.2rem;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_api_key():
    env_key = os.getenv("GOOGLE_API_KEY")
    if env_key:
        return env_key

    try:
        return st.secrets.get("GOOGLE_API_KEY", "")
    except Exception:
        return ""


def get_client(api_key):
    if not api_key:
        return None

    return genai.Client(api_key=api_key)


def extract_pdf_text(pdf_files):
    documents = []

    for pdf_file in pdf_files:
        reader = PdfReader(pdf_file)
        pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            page_text = " ".join(page_text.split())
            if page_text:
                pages.append({"page": page_number, "text": page_text})

        documents.append(
            {
                "name": pdf_file.name,
                "page_count": len(reader.pages),
                "pages": pages,
            }
        )

    return documents


def split_text_into_chunks(documents, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []

    for document in documents:
        for page in document["pages"]:
            text = page["text"]
            start = 0

            while start < len(text):
                end = min(start + chunk_size, len(text))
                chunk_text = text[start:end].strip()

                if chunk_text:
                    chunks.append(
                        {
                            "text": chunk_text,
                            "source": document["name"],
                            "page": page["page"],
                        }
                    )

                if end == len(text):
                    break

                start = max(end - overlap, start + 1)

    return chunks


def embed_texts(client, texts, model_name=DEFAULT_EMBEDDING_MODEL, task_type="RETRIEVAL_DOCUMENT"):
    embeddings = []

    progress = st.progress(0, text="Creating document embeddings...")
    for index, text in enumerate(texts, start=1):
        response = client.models.embed_content(
            model=model_name,
            contents=text,
            config=types.EmbedContentConfig(task_type=task_type),
        )

        if not response.embeddings:
            raise ValueError("The embedding API returned no vectors.")

        embeddings.append(response.embeddings[0].values)
        progress.progress(index / len(texts), text=f"Embedding chunk {index} of {len(texts)}")

    progress.empty()
    return np.array(embeddings, dtype="float32")


def save_index(embeddings, chunks):
    INDEX_DIR.mkdir(exist_ok=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_FILE))
    METADATA_FILE.write_text(json.dumps(chunks, indent=2), encoding="utf-8")


def load_index():
    if not INDEX_FILE.exists() or not METADATA_FILE.exists():
        return None, []

    index = faiss.read_index(str(INDEX_FILE))
    chunks = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    return index, chunks


def build_index(pdf_files, embedding_model, client):
    documents = extract_pdf_text(pdf_files)
    chunks = split_text_into_chunks(documents)

    if not chunks:
        raise ValueError("No readable text was found in the uploaded PDFs.")

    embeddings = embed_texts(
        client,
        [chunk["text"] for chunk in chunks],
        model_name=embedding_model,
        task_type="RETRIEVAL_DOCUMENT",
    )
    save_index(embeddings, chunks)
    return documents, chunks


def search_index(question, index, chunks, embedding_model, top_k, client):
    response = client.models.embed_content(
        model=embedding_model,
        contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )

    if not response.embeddings:
        raise ValueError("The embedding API returned no vector for the question.")

    query_embedding = response.embeddings[0].values

    query_vector = np.array([query_embedding], dtype="float32")
    distances, positions = index.search(query_vector, min(top_k, len(chunks)))

    results = []
    for distance, position in zip(distances[0], positions[0]):
        if position < 0:
            continue

        chunk = chunks[position].copy()
        chunk["distance"] = float(distance)
        results.append(chunk)

    return results


def build_prompt(question, matches):
    context_parts = []
    current_size = 0

    for match in matches:
        source_header = f"Source: {match['source']}, page {match['page']}"
        source_text = f"{source_header}\n{match['text']}"

        if current_size + len(source_text) > MAX_CONTEXT_CHARS:
            break

        context_parts.append(source_text)
        current_size += len(source_text)

    context = "\n\n---\n\n".join(context_parts)

    return f"""
You are a careful PDF question-answering assistant. Answer only from the provided context.
If the answer is not present in the context, say: "I couldn't find that in the uploaded PDFs."
Use clear, direct language. When helpful, mention the source file and page.

Context:
{context}

Question:
{question}

Answer:
""".strip()


def normalize_model_name(model_name):
    return model_name.removeprefix("models/").strip()


def get_chat_model_candidates(primary_model):
    candidates = []

    for model_name in (primary_model, *CHAT_MODEL_FALLBACKS):
        normalized = normalize_model_name(model_name)
        if normalized and normalized not in candidates:
            candidates.append(normalized)

    return candidates


def is_transient_api_error(exc):
    message = str(exc).lower()
    transient_markers = (
        "503",
        "429",
        "unavailable",
        "resource_exhausted",
        "high demand",
        "overloaded",
        "temporarily",
        "try again later",
    )

    return any(marker in message for marker in transient_markers)


def answer_question(question, matches, chat_model, client):
    prompt = build_prompt(question, matches)
    last_error = None

    for model_name in get_chat_model_candidates(chat_model):
        for attempt in range(API_RETRY_ATTEMPTS):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.25),
                )
                answer = (response.text or "").strip()
                if answer:
                    if model_name != normalize_model_name(chat_model):
                        st.caption(f"Answered with fallback model: {model_name}")
                    return answer

                return "I couldn't generate an answer from the retrieved PDF context."
            except Exception as exc:
                last_error = exc
                if not is_transient_api_error(exc):
                    raise

                if attempt < API_RETRY_ATTEMPTS - 1:
                    time.sleep(1.2 * (attempt + 1))

    raise RuntimeError(
        "Gemini is temporarily overloaded across the configured fallback models. "
        "Please try the question again in a minute."
    ) from last_error


def format_error(exc):
    message = str(exc)
    network_markers = (
        "WinError 10061",
        "ConnectError",
        "Connection refused",
        "No connection could be made",
    )

    if any(marker in message for marker in network_markers):
        return (
            "The app cannot reach the Gemini API from this Streamlit process. "
            "Restart Streamlit with normal internet access, then try processing the PDF again."
        )

    if is_transient_api_error(exc):
        return (
            "Gemini is temporarily busy or rate-limited. "
            "The app now retries and falls back to lighter models, so try the question again shortly."
        )

    return message


def get_index_stats(chunks):
    if not chunks:
        return {"chunks": 0, "sources": 0, "pages": 0}

    sources = {chunk["source"] for chunk in chunks}
    pages = {(chunk["source"], chunk["page"]) for chunk in chunks}
    return {"chunks": len(chunks), "sources": len(sources), "pages": len(pages)}


def render_metric(label, value):
    st.markdown(
        f"""
        <div class="metric">
            <span>{label}</span>
            <strong>{value}</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources(matches):
    if not matches:
        return

    st.markdown("##### Retrieved Sources")
    chips = "".join(
        f'<span class="source-chip">{escape(match["source"])} &middot; page {match["page"]}</span>'
        for match in matches
    )
    st.markdown(chips, unsafe_allow_html=True)

    for index, match in enumerate(matches, start=1):
        with st.expander(f"{index}. {match['source']} - page {match['page']}"):
            st.write(match["text"])


def initialise_state():
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_documents", [])


def render_sidebar(api_key_configured, index_ready):
    with st.sidebar:
        st.subheader("Settings")

        chat_model = st.text_input("Chat model", value=DEFAULT_CHAT_MODEL)
        embedding_model = st.text_input("Embedding model", value=DEFAULT_EMBEDDING_MODEL)
        top_k = st.slider("Source matches", min_value=2, max_value=8, value=4, step=1)

        st.divider()

        if api_key_configured:
            st.success("Gemini connection is configured.")
        else:
            st.error("Gemini connection is missing.")

        if index_ready:
            st.success("A saved PDF index is ready.")
        else:
            st.warning("Upload and index PDFs to begin.")

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        return chat_model.strip(), embedding_model.strip(), top_k


def main():
    configure_theme()
    initialise_state()

    index, chunks = load_index()
    stats = get_index_stats(chunks)
    saved_index_ready = index is not None and bool(chunks)

    api_key = get_api_key()
    chat_model, embedding_model, top_k = render_sidebar(bool(api_key), saved_index_ready)
    chat_model = chat_model or DEFAULT_CHAT_MODEL
    embedding_model = embedding_model or DEFAULT_EMBEDDING_MODEL
    client = get_client(api_key)

    st.markdown(
        """
        <section class="hero">
            <h1>RAG Chatbot for Document</h1>
            <p>Upload PDFs, build a searchable knowledge index, and ask grounded questions against the document text.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    metric_columns = st.columns(3)
    with metric_columns[0]:
        render_metric("Indexed PDFs", stats["sources"])
    with metric_columns[1]:
        render_metric("Indexed Pages", stats["pages"])
    with metric_columns[2]:
        render_metric("Text Chunks", stats["chunks"])

    left, right = st.columns([0.95, 1.05], gap="large")

    with left:
        st.markdown("### Build Knowledge Base")
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        upload_count = len(uploaded_files or [])
        st.caption(f"{upload_count} PDF{'s' if upload_count != 1 else ''} selected")

        build_disabled = not uploaded_files or client is None
        if st.button("Process PDFs", type="primary", disabled=build_disabled, use_container_width=True):
            try:
                with st.spinner("Reading PDFs and building the FAISS index..."):
                    documents, indexed_chunks = build_index(uploaded_files, embedding_model, client)

                st.session_state.last_documents = documents
                st.success(f"Indexed {len(indexed_chunks)} text chunks from {len(documents)} PDF(s).")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not build the index: {format_error(exc)}")

        if not api_key:
            st.info("Add your Gemini credential to the local .env file before processing PDFs.")

        if st.session_state.last_documents:
            st.markdown("#### Last Upload")
            for document in st.session_state.last_documents:
                readable_pages = len(document["pages"])
                st.write(f"**{document['name']}**")
                st.caption(f"{readable_pages} readable page(s) out of {document['page_count']}")

        if chunks:
            st.markdown("#### Indexed Files")
            for source in sorted({chunk["source"] for chunk in chunks}):
                page_count = len({chunk["page"] for chunk in chunks if chunk["source"] == source})
                st.write(f"**{source}**")
                st.caption(f"{page_count} indexed page(s)")

    with right:
        st.markdown("### Ask Questions")

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input("Ask anything from your indexed PDFs")
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                if client is None:
                    answer = "Add your Gemini credential before asking questions."
                    st.warning(answer)
                elif not saved_index_ready:
                    answer = "Upload and process at least one PDF first."
                    st.warning(answer)
                else:
                    try:
                        with st.spinner("Searching the index and drafting an answer..."):
                            matches = search_index(question, index, chunks, embedding_model, top_k, client)
                            answer = answer_question(question, matches, chat_model, client)

                        st.markdown(answer)
                        render_sources(matches)
                    except Exception as exc:
                        answer = f"Something went wrong while answering: {format_error(exc)}"
                        st.error(answer)

            st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
