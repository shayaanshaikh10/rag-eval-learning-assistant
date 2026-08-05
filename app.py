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

    # Sidebar toggle for context
    st.sidebar.title("Settings")
    st.session_state.show_context = st.sidebar.checkbox("Show Retrieved Chunks", value=True)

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
                    result = answer_question(prompt)
                    answer = result["answer"]
                    context_chunks = result["context_chunks"]
                    
                    message_placeholder.markdown(answer)
                    
                    if st.session_state.show_context:
                        with st.expander("Retrieved Context Chunks"):
                            for i, chunk in enumerate(context_chunks):
                                st.markdown(f"**Chunk {i+1}:**")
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
