"""
=============================================================================
EXAMPLE 8 -- Evaluation Metrics: Measuring Generation Quality
=============================================================================
Lecture reference: Chapter 11 (Evaluation Metrics)

KEY IDEA:
  How do you know if an LLM's output is "good"?
  Unlike classification (right/wrong), generation has no single correct answer.
  We use several metrics, each measuring something different:

    BLEU   -- Do the WORDS overlap? (precision-focused)
    ROUGE  -- Is the key CONTENT captured? (recall-focused)
    Cosine -- Do they MEAN the same thing? (semantic similarity)

  No single metric is perfect -- real evaluation combines multiple!

Requirements:  pip install rouge-score nltk sentence-transformers
=============================================================================
"""

import warnings
warnings.filterwarnings('ignore')

# ── 1. Setup ───────────────────────────────────────────────────────────────
print("Setting up evaluation tools...")

from sentence_transformers import SentenceTransformer
import nltk
nltk.download('punkt_tab', quiet=True)
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from sklearn.metrics.pairwise import cosine_similarity

embedder = SentenceTransformer('all-MiniLM-L6-v2')
print("Ready!\n")

# ── 2. Example texts to evaluate ──────────────────────────────────────────
#   Imagine we asked: "What is photosynthesis?"
#   The REFERENCE is the "gold standard" answer.
#   The CANDIDATES are different model outputs we want to evaluate.

reference = "Photosynthesis is the process by which plants convert sunlight into energy using carbon dioxide and water"

candidates = {
    "Good answer": "Plants use photosynthesis to convert sunlight, water, and carbon dioxide into energy",
    "Partial answer": "Photosynthesis involves sunlight and plants",
    "Wrong answer":  "Photosynthesis is when animals breathe oxygen at night",
    "Wordy but correct": "The biological process known as photosynthesis allows green plants and certain organisms to transform light energy from the sun into chemical energy, utilizing carbon dioxide from the atmosphere and water from the soil",
}

print("REFERENCE (gold standard):")
print(f"  \"{reference}\"\n")
print("We'll evaluate these candidate answers:\n")
for name, text in candidates.items():
    print(f"  [{name}]")
    print(f"  \"{text}\"\n")


# ── 3. BLEU Score ──────────────────────────────────────────────────────────
#   Measures WORD OVERLAP (precision).
#   "How many words in the candidate also appear in the reference?"
#   Score: 0.0 = no overlap, 1.0 = perfect match.
#   Limitation: Ignores meaning! "dog" and "canine" get 0 overlap.
print("=" * 65)
print("METRIC 1: BLEU (word overlap -- precision)")
print("=" * 65)
print("Checks: How many words in the output match the reference?")
print("Weakness: Ignores meaning -- synonyms score 0.\n")

ref_tokens = reference.lower().split()
smooth = SmoothingFunction().method1  # avoids 0 scores for short texts

for name, text in candidates.items():
    cand_tokens = text.lower().split()
    score = sentence_bleu([ref_tokens], cand_tokens, smoothing_function=smooth)
    bar = "#" * int(score * 40)
    print(f"  {name:<25s}  BLEU: {score:.3f}  {bar}")

print()


# ── 4. ROUGE Score ─────────────────────────────────────────────────────────
#   Measures CONTENT COVERAGE (recall).
#   "How much of the reference is captured in the candidate?"
#   ROUGE-1: single word overlap
#   ROUGE-L: longest common sequence of words
#   Score: 0.0 = nothing captured, 1.0 = everything captured.
print("=" * 65)
print("METRIC 2: ROUGE (content coverage -- recall)")
print("=" * 65)
print("Checks: How much of the reference content is captured?")
print("Weakness: Still word-based -- misses paraphrases.\n")

scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)

for name, text in candidates.items():
    scores = scorer.score(reference, text)
    r1 = scores['rouge1'].fmeasure
    rL = scores['rougeL'].fmeasure
    bar = "#" * int(r1 * 40)
    print(f"  {name:<25s}  ROUGE-1: {r1:.3f}  ROUGE-L: {rL:.3f}  {bar}")

print()


# ── 5. Semantic Similarity (Cosine) ────────────────────────────────────────
#   Measures MEANING similarity using embeddings.
#   "Do they mean the same thing, even with different words?"
#   This catches synonyms and paraphrases that BLEU/ROUGE miss!
#   Score: 0.0 = completely unrelated, 1.0 = identical meaning.
print("=" * 65)
print("METRIC 3: SEMANTIC SIMILARITY (meaning -- via embeddings)")
print("=" * 65)
print("Checks: Do they MEAN the same thing? (uses embeddings)")
print("Strength: Catches paraphrases! 'big' ~ 'large'\n")

ref_embedding = embedder.encode([reference])

for name, text in candidates.items():
    cand_embedding = embedder.encode([text])
    score = cosine_similarity(ref_embedding, cand_embedding)[0][0]
    bar = "#" * int(score * 40)
    print(f"  {name:<25s}  Cosine: {score:.3f}  {bar}")

print()


# ── 6. Side-by-side comparison ─────────────────────────────────────────────
print("=" * 65)
print("COMPARISON TABLE -- All metrics side by side")
print("=" * 65)
print(f"\n  {'Answer':<25s}  {'BLEU':>6s}  {'ROUGE-1':>8s}  {'Semantic':>9s}")
print("  " + "-" * 55)

ref_embedding = embedder.encode([reference])

for name, text in candidates.items():
    # BLEU
    cand_tokens = text.lower().split()
    bleu = sentence_bleu([ref_tokens], cand_tokens, smoothing_function=smooth)

    # ROUGE
    rouge_scores = scorer.score(reference, text)
    rouge1 = rouge_scores['rouge1'].fmeasure

    # Semantic
    cand_embedding = embedder.encode([text])
    semantic = cosine_similarity(ref_embedding, cand_embedding)[0][0]

    print(f"  {name:<25s}  {bleu:>6.3f}  {rouge1:>8.3f}  {semantic:>9.3f}")

print("""

KEY OBSERVATIONS:
  - "Wordy but correct" scores HIGH on semantic, moderate on BLEU/ROUGE
    -> It means the right thing but uses different words.
  - "Wrong answer" scores LOW on everything -- as expected.
  - "Partial answer" has moderate ROUGE but lower semantic
    -> It captures some words but misses the full meaning.

This is why you should use MULTIPLE metrics together!
""")

print("""
SUMMARY
-------
BLEU:       Word overlap (precision). Quick but misses synonyms.
ROUGE:      Content coverage (recall). Good for summaries.
Semantic:   Meaning similarity via embeddings. Best for paraphrases.
BERTScore:  Like semantic but per-word. More fine-grained.
FID:        For images -- measures realism of generated images.
Human Eval: Still the gold standard -- but expensive and slow.

Best practice: Use 2-3 automated metrics + human evaluation for
important applications.
""")
