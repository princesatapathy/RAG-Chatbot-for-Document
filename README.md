# RAG Chatbot for Document

A Streamlit app that lets you upload PDF files, build a local FAISS index, and ask Gemini grounded questions over the indexed document text.

## Setup

1. Install dependencies:

```bash
pip install -r requirement.txt
```

2. Create a `.env` file:

```bash
GOOGLE_API_KEY=your_google_api_key_here
```

3. Run the app:

```bash
streamlit run app.py
```

The API key is read from `.env` or Streamlit secrets. It is not shown in the frontend.
