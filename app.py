import streamlit as st
import os
import pandas as pd
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from retrieval_generation import answer_question

st.set_page_config(page_title="Course Companion", page_icon="📚", layout="wide")

st.title("📚 Course Companion")
st.subheader("RAG-based Learning Assistant with Automated Evaluation")

tab1, tab2 = st.tabs(["💬 Chat", "📊 Evaluation Dashboard"])

with tab1:
    st.markdown("Ask questions about your course material!")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "context" in message and st.session_state.get("show_context", False):
                with st.expander("Retrieved Context Chunks"):
                    for i, chunk in enumerate(message["context"]):
                        st.markdown(f"**Chunk {i+1}:**")
                        st.info(chunk)

    # Sidebar settings & file uploader
    st.sidebar.title("⚙️ Settings & Data")
    st.session_state.show_context = st.sidebar.checkbox("Show Retrieved Chunks", value=True)
    top_k = st.sidebar.slider("Retriever Top-K Chunks", min_value=1, max_value=10, value=4, help="Number of top relevant chunks to pull from vector DB")

    st.sidebar.markdown("---")
    st.sidebar.subheader("📄 Upload & Ingest Material")
    uploaded_file = st.sidebar.file_uploader("Upload a Course PDF", type=["pdf"])
    
    if uploaded_file is not None:
        save_path = os.path.join(os.path.dirname(__file__), "data", uploaded_file.name)
        if st.sidebar.button("Process & Ingest PDF"):
            with st.sidebar.status("Ingesting PDF...", expanded=True) as status:
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                st.write(f"Saved to `data/{uploaded_file.name}`")
                
                # Import and run ingestion
                from ingestion import ingest_pdf
                ingest_pdf(save_path)
                
                # Clear cached retriever to pick up new documents
                from retrieval_generation import _cached
                _cached.clear()
                
                status.update(label="Ingestion Complete! 🎉", state="complete")
            st.sidebar.success(f"Ingested `{uploaded_file.name}` into ChromaDB!")

    st.sidebar.markdown("---")
    st.sidebar.subheader("🗑️ Vector Database")
    if st.sidebar.button("Reset / Clear Vector DB"):
        chroma_path = os.path.join(os.path.dirname(__file__), "chroma_db")
        if os.path.exists(chroma_path):
            try:
                import chromadb
                client = chromadb.PersistentClient(path=chroma_path)
                client.delete_collection("course_materials")
            except Exception as e:
                pass
            from retrieval_generation import _cached
            _cached.clear()
            st.sidebar.success("Vector DB cleared! Upload a new PDF to start fresh.")
        else:
            st.sidebar.info("Vector DB is already empty.")

    # React to user input
    if prompt := st.chat_input("What is this course about?"):
        # Display user message in chat message container
        st.chat_message("user").markdown(prompt)
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Display assistant response in chat message container
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            with st.spinner("Searching for answers..."):
                try:
                    result = answer_question(prompt, k=top_k)
                    answer = result["answer"]
                    context_chunks = result["context_chunks"]
                    
                    message_placeholder.markdown(answer)
                    
                    if st.session_state.show_context:
                        with st.expander(f"Retrieved Context Chunks ({len(context_chunks)} Top Matches)"):
                            for i, chunk in enumerate(context_chunks):
                                st.markdown(f"**Retrieved Snippet {i+1} of {len(context_chunks)}:**")
                                st.info(chunk)
                                
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer,
                        "context": context_chunks
                    })
                except Exception as e:
                    st.error(f"Error generating answer: {e}")
                    st.info("Make sure you have ingested the PDF and set your API keys.")

with tab2:
    st.header("Evaluation Results")
    st.markdown("This dashboard displays the automated evaluation scores of the RAG pipeline using **ragas**.")
    
    results_path = os.path.join(os.path.dirname(__file__), "results", "evaluation_results.csv")
    if os.path.exists(results_path):
        df = pd.read_csv(results_path)
        
        st.subheader("Metrics Overview")
        metrics = ["faithfulness", "answer_relevance", "context_precision", "context_recall"]
        cols = st.columns(len(metrics))
        for i, metric in enumerate(metrics):
            if metric in df.columns:
                avg_score = df[metric].mean()
                cols[i].metric(label=metric.replace("_", " ").title(), value=f"{avg_score:.2f}")
        
        st.subheader("Detailed Results")
        st.dataframe(df)
    else:
        st.info("No evaluation results found. Run `python src/evaluation.py` to generate them.")
