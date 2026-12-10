# 📚 Course Companion — RAG-based Learning Assistant with Automated Evaluation

> An LLM-powered Q&A system over real educational content, featuring a built-in automated evaluation pipeline (**Ragas**) that measures faithfulness, answer relevance, and retrieval quality.

---

## 🎯 Overview

**Course Companion** is designed to solve the hallucination and trust problem in AI-driven education. Rather than relying on unconstrained LLM knowledge, Course Companion retrieves specific contexts from course lecture notes/PDFs and answers strictly based on the provided material.

What sets this project apart is its **Automated Evaluation Pipeline**: instead of assuming the model works well, Course Companion quantitatively benchmarks RAG performance using industry-standard metrics (**Ragas** framework).

---

## 🏗️ Architecture

```
[ Course PDF / Notes ]
       │
       ▼
  pdfplumber ──► RecursiveCharacterTextSplitter ──► SentenceTransformers (all-MiniLM-L6-v2)
                                                                │
                                                                ▼
                                                        [ ChromaDB Vector Store ]
                                                                │
 [ User Query ] ───────────────────────────────────────────────►│ Top-K Retriever (k=4)
                                                                │
                                                                ▼
                                                      [ Grounded Context Chunks ]
                                                                │
                                                                ▼
                                                   Constrained Prompt + LLM
                                                     (Gemini / OpenAI)
                                                                │
                                                                ▼
                                                       [ Grounded Answer ]
                                                                │
                                                                ▼
                                                  Evaluation Pipeline (Ragas)
                                           ┌────────────────────┴──────────────────┐
                                           ▼                                       ▼
                              Faithfulness & Relevance               Context Precision & Recall
```

---

## ✨ Key Features

- **Strict Grounding**: A constrained prompt tells the model to answer *only* from the retrieved context and to reply `"I don't know"` when the context doesn't contain the answer, reducing ungrounded hallucinations.
- **Automated Quality Evaluation**: **Ragas** scores Faithfulness, Answer Relevance, Context Precision, and Context Recall against ground-truth answers.
- **Transparent UI**: Streamlit interface with chat, a collapsible view of the retrieved chunks, PDF upload, an adjustable Top-K slider (1–10), and an Evaluation Dashboard tab.
- **Fast Repeat Queries**: The embedding model, LLM client, and retriever are cached as singletons, so they load once per process rather than on every question. Dependencies are managed with **`uv`**.

---

## 🛠️ Tech Stack

- **Package Manager**: [`uv`](https://github.com/astral-sh/uv) (Fast Python package installer & resolver)
- **Framework & Orchestration**: LangChain (`langchain-core`, `langchain-community`)
- **PDF Extraction**: `pdfplumber`
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (Local & Open Source)
- **Vector Database**: `ChromaDB`
- **Evaluation**: `Ragas`, `datasets`, `pandas`
- **User Interface**: `Streamlit`
- **LLM Integrations**: Google Gemini (`langchain-google-genai`), OpenAI (`langchain-openai`)

---

## 📁 Project Structure

```
course-companion/
├── app.py                     # Streamlit User Interface (Chat + Eval Dashboard)
├── pyproject.toml             # uv Project & dependency configuration
├── .env.example               # Environment variables template
├── .gitignore                 # Git ignore file for security & clean repository
├── data/
│   ├── Module 1 Fundamentals of Neural Networks.pdf  # Course material (30 pages)
│   ├── sample_lecture.pdf     # Sample course material (Cell Biology & Thermodynamics)
│   └── test_set.csv           # Evaluation questions with ground-truth answers
├── scripts/
│   └── generate_sample_pdf.py # Helper utility to generate test PDFs
├── src/
│   ├── ingestion.py           # Text extraction, chunking, and ChromaDB vector indexing
│   ├── retrieval_generation.py# Top-K retrieval & LLM generation with safety constraints
│   └── evaluation.py          # Ragas scoring pipeline & results exporter
└── results/                   # Created by evaluation runs (not committed)
    └── evaluation_results.csv # Saved metrics from automated evaluation runs
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites
Ensure you have **`uv`** installed. The project requires **Python 3.14+**; `uv sync` will download it if needed.
```bash
# Install uv if you haven't already
pip install uv
```

### 2. Installation
Clone the repository and install dependencies using `uv`:
```bash
git clone https://github.com/shayaanshaikh10/rag-eval-learning-assistant.git
cd rag-eval-learning-assistant
uv sync
```

### 3. Environment Configuration
Copy the `.env.example` file to `.env` and add your API key:
```bash
cp .env.example .env
```
Inside `.env`:
```env
GOOGLE_API_KEY="your_gemini_api_key_here"
# OR
OPENAI_API_KEY="your_openai_api_key_here"
```
If both keys are set, Gemini is used.

---

## 📖 Usage

### Step 1: Ingest Course Material
Process lecture PDFs into chunked vector embeddings:
```bash
uv run python src/ingestion.py
```
With no argument, every PDF in `data/` is ingested. *(Optionally specify a single PDF: `uv run python src/ingestion.py path/to/your_course.pdf`)*

> Note: re-running ingestion adds the chunks again. Use **Reset / Clear Vector DB** in the app sidebar before re-ingesting.

### Step 2: Run the Streamlit Application
Launch the interactive learning assistant UI:
```bash
uv run streamlit run app.py
```
Access the application at `http://localhost:8501`.

### Step 3: Run Automated Evaluation
Score your RAG pipeline against the ground-truth evaluation set:
```bash
uv run python src/evaluation.py
```
Results will be displayed in the console and saved to `results/evaluation_results.csv`, which automatically populates the **Evaluation Dashboard** tab in the Streamlit app.

---

## 📊 Evaluation Metrics

Course Companion evaluates performance across 4 key dimensions using **Ragas**:

1. **Faithfulness**: Measures whether the answer is strictly derived from the context without hallucinated statements.
2. **Answer Relevance**: Evaluates how directly the answer addresses the user's question.
3. **Context Precision**: Assesses whether high-value relevant chunks are ranked higher in retrieval.
4. **Context Recall**: Verifies if all necessary context needed to answer the ground-truth question was successfully retrieved.

---

## 🧭 Limitations & Next Steps

- The evaluation set (`data/test_set.csv`) is a small seed set; the next step is a larger benchmark that includes unanswerable questions.
- The same LLM generates answers and acts as the Ragas judge; a separate judge model would reduce self-preference bias.
- Chunks carry no source or page metadata yet, so answers don't cite pages.
- Retrieval is pure vector search; hybrid search (BM25 + vectors) and a cross-encoder reranker are planned.
- Each question is answered independently (no conversation memory for follow-ups).
