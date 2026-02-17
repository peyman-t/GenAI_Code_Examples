import nltk
try:
    from rouge_score import rouge_scorer
    print("rouge_score imported")
except Exception as e:
    print(f"rouge_score failed: {e}")

try:
    from sentence_transformers import SentenceTransformer
    print("sentence_transformers imported")
except Exception as e:
    print(f"sentence_transformers failed: {e}")
