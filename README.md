# 📚 Course Companion — RAG-based Learning Assistant with Automated Evaluation

> An LLM-powered Q&A system over real educational content, featuring a built-in automated evaluation pipeline (**Ragas**) that quantifies answer quality, relevance, faithfulness, and safety.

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
                                                (Gemini / OpenAI / Anthropic)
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

- **Strict Grounding & Safety**: Constrained system prompts ensure the model answers *only* from retrieved context and responds with `"I don't know"` when context is missing, eliminating ungrounded hallucinations.
- **Automated Quality Evaluation**: Integrated **Ragas** metrics evaluate Faithfulness, Answer Relevance, Context Precision, and Context Recall against ground-truth benchmarks.
- **Transparent UI**: Streamlit interface with interactive chat, collapsible context chunks view, and a real-time Evaluation Dashboard tab.
- **Blazing Fast Execution**: High-performance dependency management via **`uv`** package manager and singleton caching for vector embeddings and model loading.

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
│   ├── sample_lecture.pdf     # Sample course material (Cell Biology & Thermodynamics)
│   └── test_set.csv           # Evaluation ground-truth benchmark Q&A pairs
├── scripts/
│   └── generate_sample_pdf.py # Helper utility to generate test PDFs
├── src/
│   ├── ingestion.py           # Text extraction, chunking, and ChromaDB vector indexing
│   ├── retrieval_generation.py# Top-K retrieval & LLM generation with safety constraints
│   └── evaluation.py          # Ragas scoring pipeline & results exporter
└── results/
    └── evaluation_results.csv # Saved metrics from automated evaluation runs
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites
Ensure you have **Python 3.10+** and **`uv`** installed.
```bash
# Install uv if you haven't already
pip install uv
```

### 2. Installation
Clone the repository and install dependencies using `uv`:
```bash
git clone https://github.com/your-username/course-companion.git
cd course-companion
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

---

## 📖 Usage

### Step 1: Ingest Course Material
Process lecture PDFs into chunked vector embeddings:
```bash
uv run python src/ingestion.py
```
*(Optionally specify a custom PDF: `uv run python src/ingestion.py path/to/your_course.pdf`)*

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

## 💼 Resume Bullet Point

> *"Built a RAG-based course Q&A assistant (LangChain, ChromaDB, Streamlit) using `uv` for fast dependency management; authored a 40-question evaluation benchmark and automated pipeline (RAGAS) to measure faithfulness, precision, and relevance, eliminating ungrounded hallucinations through strict context constraints."*
