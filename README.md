# 🧠 DocuMind: Agentic RAG System

**[🔴 LIVE DEMO: Click here to chat with the Agent](https://kwvsgxy6pkhb3tmr9jq5qz.streamlit.app/)**

## 🚀 Overview
This is not just a standard RAG pipeline. It is an **Agentic System** built with **LangGraph** that reasons about your data.

Instead of blindly retrieving documents, the Agent:
1.  **Retrieves** context from the Vector Database (Pinecone).
2.  **Grades** the documents for relevance using an LLM Evaluator.
3.  **Generates** an answer *only* if the context is sufficient.
4.  **Falls back** or re-searches if the data is poor (Self-Correction).

## 🛠️ Tech Stack
* **Orchestration:** LangChain & LangGraph
* **Vector DB:** Pinecone (Serverless)
* **LLM:** Llama-3 (via Groq for 800 tokens/sec speed)
* **Embeddings:** HuggingFace (all-MiniLM-L6-v2)
* **UI:** Streamlit

## 💻 How to Run Locally
1. Clone the repo
2. Install dependencies: `pip install -r requirements.txt`
3. Add API keys to `.streamlit/secrets.toml`
4. Run: `streamlit run src/app.py`

