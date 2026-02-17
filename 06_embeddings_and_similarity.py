"""
=============================================================================
EXAMPLE 6 — Text Embeddings & Similarity
=============================================================================
Lecture reference: Chapter 10 (APIs — Embeddings) and Chapter 13 (RAG)

KEY IDEA:
  An EMBEDDING converts text into a list of numbers (a "vector").
  Similar texts -> similar vectors. This is how search, recommendations,
  and RAG systems work under the hood.

  "king" -> [0.2, 0.8, 0.1, ...]     ← numbers that capture meaning
  "queen" -> [0.2, 0.7, 0.1, ...]    ← similar to "king"!
  "pizza" -> [0.9, 0.1, 0.6, ...]    ← very different numbers

  We measure similarity with COSINE SIMILARITY:
    1.0 = identical meaning
    0.0 = completely unrelated

  This example uses a free, local model (no API key needed!).

Requirements:  pip install sentence-transformers scikit-learn
               (first run downloads a ~90MB model)
=============================================================================
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ── 1. Load a pre-trained embedding model ──────────────────────────────────
#   This model converts any text into a vector of 384 numbers.
#   It runs locally on your computer — no API key needed!
print("Loading embedding model (first run downloads ~90MB)...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model loaded!\n")

# ── 2. Convert sentences to vectors ────────────────────────────────────────
sentences = [
    "The cat sat on the mat",               # 0: about a cat
    "A kitten was resting on the rug",       # 1: similar meaning!
    "Python is a popular programming language",  # 2: about programming
    "JavaScript is used for web development",    # 3: also programming
    "The weather is sunny today",            # 4: about weather
]

# Each sentence becomes a vector of 384 numbers
embeddings = model.encode(sentences)

print("Each sentence -> a vector of numbers:")
print(f"  Sentence: '{sentences[0]}'")
print(f"  Vector:   [{embeddings[0][0]:.4f}, {embeddings[0][1]:.4f}, "
      f"{embeddings[0][2]:.4f}, ... ] (384 numbers total)\n")


# ── 3. Compute similarity between all pairs ────────────────────────────────
#   Cosine similarity: 1.0 = same meaning, 0.0 = unrelated
sim_matrix = cosine_similarity(embeddings)

print("SIMILARITY MATRIX (1.0 = identical, 0.0 = unrelated):")
print("-" * 65)
# Print header
print(f"{'':>45}", end="")
for i in range(len(sentences)):
    print(f"  [{i}]", end="")
print()

for i, sent in enumerate(sentences):
    short = sent[:40] + "..." if len(sent) > 40 else sent
    print(f"  [{i}] {short:<40}", end="")
    for j in range(len(sentences)):
        score = sim_matrix[i][j]
        print(f" {score:.2f}", end="")
    print()

print("""
Notice:
  - "cat on mat" ↔ "kitten on rug"     = HIGH similarity (same meaning!)
  - "Python" ↔ "JavaScript"            = MODERATE similarity (both programming)
  - "cat on mat" ↔ "sunny weather"     = LOW similarity (unrelated topics)
""")


# ── 4. Semantic Search: Find the most relevant sentence ────────────────────
#   This is exactly how search engines and RAG systems work!
print("=" * 65)
print("SEMANTIC SEARCH DEMO")
print("=" * 65)

# Our "knowledge base" (imagine these are documents in a company database)
documents = [
    "To reset your password, go to Settings > Security > Change Password.",
    "Our refund policy allows returns within 30 days of purchase.",
    "The company was founded in 2015 by three university friends.",
    "For technical support, email help@example.com or call 1-800-HELP.",
    "We offer free shipping on orders over $50 in the continental US.",
    "Employee vacation policy: 20 days per year for full-time staff.",
]

# Convert all documents to vectors (do this ONCE, store the results)
doc_embeddings = model.encode(documents)

# Now a user asks a question:
queries = [
    "How do I change my password?",
    "Can I return a product?",
    "How do I contact support?",
]

for query in queries:
    # Convert the query to a vector
    query_embedding = model.encode([query])

    # Compare with all documents
    scores = cosine_similarity(query_embedding, doc_embeddings)[0]

    # Find the best match
    best_idx = np.argmax(scores)
    best_score = scores[best_idx]

    print(f"\nQuery: \"{query}\"")
    print(f"  Best match (score {best_score:.2f}): \"{documents[best_idx]}\"")

print("""

This is the RETRIEVAL step in RAG (Retrieval-Augmented Generation):
  1. User asks a question
  2. Convert question to a vector (embedding)
  3. Find the most similar documents in your database
  4. Feed those documents to the LLM as context
  5. LLM answers based on the retrieved documents

See Example 7 for a complete RAG system!
""")

print("""
SUMMARY
-------
- Embeddings convert text to vectors (lists of numbers).
- Similar texts have similar vectors.
- Cosine similarity measures how similar two vectors are (0 to 1).
- This powers: search engines, recommendations, RAG, and clustering.
- You can use free local models (sentence-transformers) or API models
  (OpenAI text-embedding-3-small, Anthropic via Voyage AI).
""")
