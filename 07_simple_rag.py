"""
=============================================================================
EXAMPLE 7 — Simple RAG (Retrieval-Augmented Generation) System
=============================================================================
Lecture reference: Chapter 13 (RAG: Retrieval-Augmented Generation)

KEY IDEA:
  LLMs sometimes "hallucinate" — they confidently say things that are wrong.
  RAG fixes this by:
    1. RETRIEVING relevant documents from a knowledge base
    2. Feeding those documents to the LLM as context
    3. The LLM GENERATES an answer based on the provided facts

  User Question -> Search Knowledge Base -> Get Relevant Docs -> LLM Answers

  This means:
    ✓ Answers are grounded in real documents (fewer hallucinations)
    ✓ You can update the knowledge base without retraining the model
    ✓ You can cite sources ("Based on Policy Document v2.3...")

  This example builds a complete (but simple!) RAG system.

Requirements:  pip install sentence-transformers anthropic
               (Set ANTHROPIC_API_KEY environment variable for Part 3)
=============================================================================
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ── 1. Create a knowledge base ─────────────────────────────────────────────
#   In a real system, these would be documents, wiki pages, PDFs, etc.
#   stored in a vector database (Pinecone, ChromaDB, Weaviate).
#   Here we just use a simple Python list.

knowledge_base = [
    {
        "id": "policy-001",
        "title": "Remote Work Policy",
        "content": "Employees may work remotely up to 3 days per week. "
                   "Remote days must be approved by the direct manager at least "
                   "24 hours in advance. A stable internet connection is required. "
                   "Employees must be available on Slack during core hours (10am-4pm)."
    },
    {
        "id": "policy-002",
        "title": "Annual Leave",
        "content": "Full-time employees receive 22 days of annual leave per year. "
                   "Part-time employees receive a pro-rata amount. Leave must be "
                   "requested at least 2 weeks in advance for periods over 3 days. "
                   "Unused leave can be carried over (max 5 days) to the next year."
    },
    {
        "id": "policy-003",
        "title": "Expense Reimbursement",
        "content": "Business expenses over $25 require a receipt. Submit expenses "
                   "through the Finance Portal within 30 days. Travel meals are "
                   "capped at $60/day. Hotel bookings must be pre-approved by "
                   "your department head."
    },
    {
        "id": "policy-004",
        "title": "IT Security",
        "content": "All employees must use two-factor authentication (2FA) for "
                   "company accounts. Passwords must be at least 12 characters. "
                   "Do not share credentials. Report any security incidents to "
                   "security@company.com within 1 hour."
    },
    {
        "id": "policy-005",
        "title": "Onboarding",
        "content": "New employees receive a company laptop on day one. IT setup "
                   "takes approximately 2 hours. All new hires must complete "
                   "compliance training within the first week. Your buddy will "
                   "be assigned by your manager."
    },
]


# ── 2. Build the retrieval system ──────────────────────────────────────────
print("Loading embedding model...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# Pre-compute embeddings for all documents (in production, do this once and store)
doc_texts = [doc["content"] for doc in knowledge_base]
doc_embeddings = embedder.encode(doc_texts)
print(f"Indexed {len(knowledge_base)} documents.\n")


def retrieve(query, top_k=2):
    """
    Find the top_k most relevant documents for a given query.
    This is the RETRIEVAL step of RAG.
    """
    # Convert the question to a vector
    query_embedding = embedder.encode([query])

    # Compare with all document vectors
    scores = cosine_similarity(query_embedding, doc_embeddings)[0]

    # Get the indices of the top_k highest scores
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append({
            "document": knowledge_base[idx],
            "score": scores[idx],
        })
    return results


# ── 3. Test retrieval ──────────────────────────────────────────────────────
print("=" * 65)
print("STEP 1: RETRIEVAL — Finding relevant documents")
print("=" * 65)

test_questions = [
    "How many days can I work from home?",
    "What's the password policy?",
    "How do I submit travel expenses?",
]

for question in test_questions:
    results = retrieve(question, top_k=1)
    best = results[0]
    print(f"\nQ: \"{question}\"")
    print(f"   -> Retrieved: [{best['document']['id']}] {best['document']['title']}"
          f" (score: {best['score']:.2f})")
    print(f"   -> Content: \"{best['document']['content'][:80]}...\"")

print()


# ── 4. Build the full RAG pipeline (Retrieval + Generation) ────────────────
print("=" * 65)
print("STEP 2: FULL RAG — Retrieval + LLM Generation")
print("=" * 65)


def build_rag_prompt(question, retrieved_docs):
    """
    Build a prompt that includes the retrieved documents as context.
    This is the key pattern: context + question -> grounded answer.
    """
    # Format the retrieved documents
    context_parts = []
    for i, result in enumerate(retrieved_docs, 1):
        doc = result["document"]
        context_parts.append(
            f"[Source: {doc['id']} — {doc['title']}]\n{doc['content']}"
        )
    context = "\n\n".join(context_parts)

    # Build the final prompt
    prompt = f"""Answer the question based ONLY on the following company documents.
If the answer is not in the documents, say "I don't have information about that."
Always mention which source document(s) you used.

DOCUMENTS:
{context}

QUESTION: {question}

ANSWER:"""
    return prompt


# Demo: show the prompt that would be sent to the LLM
question = "Can I work from home on Fridays? Do I need approval?"
retrieved = retrieve(question, top_k=2)

print(f"\nUser asks: \"{question}\"\n")
print("Retrieved documents:")
for r in retrieved:
    print(f"  - [{r['document']['id']}] {r['document']['title']} "
          f"(score: {r['score']:.2f})")

rag_prompt = build_rag_prompt(question, retrieved)
print(f"\nFull prompt sent to LLM:\n{'─' * 50}")
print(rag_prompt)
print(f"{'─' * 50}")

# ── 5. (Optional) Send to Claude API ──────────────────────────────────────
try:
    from anthropic import Anthropic
    client = Anthropic()

    print("\nSending to Claude API...")
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=300,
        system="You are a helpful HR assistant. Be concise and cite your sources.",
        messages=[{"role": "user", "content": rag_prompt}]
    )
    print(f"\nClaude's answer:\n{response.content[0].text}")

except Exception as e:
    print(f"\n⚠️  Skipped LLM call ({e})")
    print("   Set ANTHROPIC_API_KEY to see the full RAG pipeline in action.")
    print("""
   Expected answer (from Claude):
   "Yes, you can work from home on Fridays. According to the Remote Work
   Policy (policy-001), employees may work remotely up to 3 days per week.
   However, you do need approval — remote days must be approved by your
   direct manager at least 24 hours in advance."
""")


print("""
SUMMARY
-------
RAG = Retrieval + Augmented Generation

How it works:
  1. Convert all your documents to vectors (embeddings) — do this ONCE
  2. When a user asks a question, convert the question to a vector
  3. Find the most similar documents (cosine similarity)
  4. Build a prompt: "Answer based on THESE documents: ..."
  5. Send to LLM -> get a grounded, sourced answer

Why it matters:
  ✓ Reduces hallucinations (answers come from real documents)
  ✓ Always up to date (just add new documents, no retraining)
  ✓ Can cite sources (the user knows WHERE the answer came from)
  ✓ Works with ANY LLM (Claude, GPT, Llama, Mistral)

Production tools: ChromaDB, Pinecone, Weaviate (vector databases)
""")
