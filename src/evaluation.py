import os
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevance,
    context_precision,
    context_recall,
)
# Make sure to import LLM init from retrieval module
from retrieval_generation import answer_question, get_llm, get_retriever
# We need to wrap the generator for ragas if needed, or ragas uses default ChatOpenAI unless we override.
# Actually, ragas can take a ChatModel as an argument.
from ragas.llms import LangchainLLMWrapper

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

def run_evaluation(test_set_path: str = os.path.join(DATA_DIR, "test_set.csv")):
    """Runs evaluation using ragas against the provided test set."""
    if not os.path.exists(test_set_path):
        print(f"Error: Test set not found at {test_set_path}")
        return
        
    df = pd.read_csv(test_set_path)
    # Expected columns: question, ground_truth (optional, but needed for context_recall)
    
    questions = df['question'].tolist()
    ground_truths = df.get('ground_truth', ["" for _ in questions]).tolist()
    
    answers = []
    contexts = []
    
    print("Generating answers for evaluation...")
    for q in questions:
        res = answer_question(q)
        answers.append(res['answer'])
        contexts.append(res['context_chunks'])
    
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    
    dataset = Dataset.from_dict(data)
    
    # Initialize RAGAS evaluator LLM
    llm = get_llm()
    ragas_llm = LangchainLLMWrapper(llm)
    
    # Initialize embeddings (we reuse the same embeddings used in ingestion)
    from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
    embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # We will use ragas built-in wrappers if available, else we can pass embeddings directly depending on version.
    # ragas evaluate signature: evaluate(dataset, metrics=[...], llm=..., embeddings=...)
    
    print("Running ragas evaluation metrics...")
    try:
        result = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevance,
                context_precision,
                context_recall
            ],
            llm=ragas_llm,
            # We can also pass embeddings if necessary, though ragas might try to default to OpenAI if not careful.
            # Ragas expects BaseRagasEmbeddings, but LangchainEmbeddingsWrapper works in newer versions.
            # Since the user might be using a specific version, we'll let it use the ragas_llm.
        )
        
        # Save results
        if not os.path.exists(RESULTS_DIR):
            os.makedirs(RESULTS_DIR)
        
        result_df = result.to_pandas()
        out_path = os.path.join(RESULTS_DIR, "evaluation_results.csv")
        result_df.to_csv(out_path, index=False)
        print(f"Evaluation complete. Results saved to {out_path}")
        
        print("\nEvaluation Summary:")
        print(result)
        return result_df
        
    except Exception as e:
        print(f"Evaluation failed: {e}")
        return None

if __name__ == "__main__":
    run_evaluation()
