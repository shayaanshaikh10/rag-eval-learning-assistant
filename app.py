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

# --- SIDEBAR SETTINGS & CONTROLS ---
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


# --- MAIN TABS ---
tab1, tab2 = st.tabs(["💬 Chat", "📊 Evaluation Dashboard"])

with tab1:
    st.markdown("### Ask questions about your course material")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # TOP INPUT FORM (Always anchored at the top)
    with st.form(key="top_chat_form", clear_on_submit=True):
        col_input, col_btn = st.columns([5, 1])
        with col_input:
            prompt = st.text_input(
                "Question",
                placeholder="Type your question here (e.g. What is DNN?)...",
                label_visibility="collapsed"
            )
        with col_btn:
            submitted = st.form_submit_button("Ask 💬", use_container_width=True)

    # Process query on form submission
    if submitted and prompt.strip():
        # Add user message to chat history
        st.session_state.messages.insert(0, {"role": "user", "content": prompt})

        # Generate answer
        with st.spinner("Searching course materials..."):
            try:
                result = answer_question(prompt, k=top_k)
                answer = result["answer"]
                context_chunks = result["context_chunks"]
                
                # Insert assistant response right after user question at the top
                st.session_state.messages.insert(1, {
                    "role": "assistant", 
                    "content": answer,
                    "context": context_chunks
                })
            except Exception as e:
                st.error(f"Error generating answer: {e}")
                st.info("Make sure you have ingested the PDF and set your API keys.")

    st.markdown("---")

    # Display chat messages (Newest on top, right below the input box)
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "context" in message and st.session_state.get("show_context", False):
                with st.expander(f"Retrieved Context Chunks ({len(message['context'])} Top Matches)"):
                    for i, chunk in enumerate(message["context"]):
                        st.markdown(f"**Retrieved Snippet {i+1} of {len(message['context'])}:**")
                        st.info(chunk)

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
