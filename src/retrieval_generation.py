import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
from langchain_core.prompts import PromptTemplate

# Try to load LLM providers
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    has_google = True
except ImportError:
    has_google = False

try:
    from langchain_openai import ChatOpenAI
    has_openai = True
except ImportError:
    has_openai = False

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db")

# Module-level cache so heavy objects load only once per process
_cached = {}

def get_llm():
    """Initializes and returns the LLM (cached after first call)."""
    if "llm" not in _cached:
        if os.getenv("GOOGLE_API_KEY") and has_google:
            _cached["llm"] = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0)
        elif os.getenv("OPENAI_API_KEY") and has_openai:
            _cached["llm"] = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        else:
            raise ValueError("No valid API key found. Please set GOOGLE_API_KEY or OPENAI_API_KEY in .env")
    return _cached["llm"]

def get_retriever(collection_name: str = "course_materials", k: int = 4):
    """Initializes the ChromaDB retriever (cached after first call)."""
    cache_key = f"retriever_{collection_name}_{k}"
    if cache_key not in _cached:
        if not os.path.exists(CHROMA_DB_DIR):
            raise FileNotFoundError(f"ChromaDB not found at {CHROMA_DB_DIR}. Please run ingestion first.")
        
        if "embeddings" not in _cached:
            _cached["embeddings"] = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
        
        db = Chroma(
            persist_directory=CHROMA_DB_DIR,
            embedding_function=_cached["embeddings"],
            collection_name=collection_name
        )
        _cached[cache_key] = db.as_retriever(search_kwargs={"k": k})
    return _cached[cache_key]

def answer_question(question: str, k: int = 4) -> dict:
    """Retrieves context and generates an answer, strictly grounded in the context."""
    retriever = get_retriever(k=k)
    llm = get_llm()
    
    docs = retriever.invoke(question)
    context_text = "\n\n".join([doc.page_content for doc in docs])
    
    prompt_template = """You are a helpful teaching assistant. Answer the question based ONLY on the following context.
If the answer is not contained in the context, you must strictly reply with "I don't know." Do not try to make up an answer.

Context:
{context}

Question:
{question}

Answer:"""
    
    prompt = PromptTemplate.from_template(prompt_template)
    chain = prompt | llm
    
    response = chain.invoke({"context": context_text, "question": question})
    
    # Extract the text from the response
    raw = response.content if hasattr(response, 'content') else str(response)
    if isinstance(raw, list):
        # Gemini returns content as a list of blocks: [{'type': 'text', 'text': '...'}]
        answer_text = " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in raw
        )
    else:
        answer_text = str(raw)

    return {
        "answer": answer_text,
        "context_chunks": [doc.page_content for doc in docs]
    }

if __name__ == "__main__":
    q = "What is the main topic of the lecture?"
    print(f"Question: {q}")
    try:
        result = answer_question(q)
        print(f"\nAnswer:\n{result['answer']}")
    except Exception as e:
        print(f"Error: {e}")
