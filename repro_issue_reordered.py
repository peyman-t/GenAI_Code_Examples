import nltk

print("Trying sentence_transformers FIRST...")
try:
    from sentence_transformers import SentenceTransformer
    print("sentence_transformers imported SUCCESS")
except Exception as e:
    print(f"sentence_transformers failed: {e}")

print("\nThen rouge_score...")
try:
    from rouge_score import rouge_scorer
    print("rouge_score imported SUCCESS")
except Exception as e:
    print(f"rouge_score failed: {e}")
