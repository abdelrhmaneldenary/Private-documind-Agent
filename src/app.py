import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.ingestion import load_and_chunk_pdf

import streamlit as st
from ingestion import load_and_chunk_pdf
from vector_store import create_vector_db
from graph.workflow import get_app

st.set_page_config(page_title="DocuMind Agent", layout="wide")
st.title("🧠 DocuMind: Agentic RAG")

# Sidebar
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF", type="pdf")
    if uploaded_file and st.button("Process PDF"):
        with st.spinner("Agent is reading..."):
            chunks = load_and_chunk_pdf(uploaded_file)
            create_vector_db(chunks)
            st.success("Knowledge Base Updated!")

# Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if prompt := st.chat_input("Ask your agent..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agent is thinking..."):
            app = get_app()
            # Run the graph
            inputs = {"question": prompt}
            result = app.invoke(inputs)
            
            response = result['generation']
            st.write(response)
            
            # Optional: Show the reasoning steps (Great for interviews!)
            with st.expander("View Agent Reasoning"):
                st.write(f"Retrieved {len(result['documents'])} relevant docs.")
                
    st.session_state.messages.append({"role": "assistant", "content": response})