"""
=============================================================================
EXAMPLE 4 — Prompt Engineering Techniques
=============================================================================
Lecture reference: Chapter 9 (Prompt Engineering)

KEY IDEA:
  Prompt engineering is HOW you talk to an LLM to get the best results.
  The same model can give very different answers depending on how you ask.

  This example shows the 6 core techniques from the lecture, with
  ready-to-use prompt templates. You can copy-paste these into ChatGPT,
  Claude, or any LLM to see the difference.

  No API key needed — this is about the PROMPTS themselves, not the code.
  (See Example 5 for actual API calls.)

Requirements:  None (just Python to run the prints)
=============================================================================
"""


# ── 1. ZERO-SHOT: Just ask directly, no examples ──────────────────────────
#   Works for simple tasks. The model uses its training knowledge.
print("=" * 70)
print("TECHNIQUE 1: ZERO-SHOT")
print("=" * 70)

zero_shot_prompt = """Classify this customer review as POSITIVE, NEGATIVE, or NEUTRAL.

Review: "The laptop arrived on time but the battery life is disappointing."

Classification:"""

print(zero_shot_prompt)
print("\n-> You just ask. No examples. The model figures it out from context.\n")


# ── 2. FEW-SHOT: Give 2-3 examples first ──────────────────────────────────
#   Much more reliable! The model learns the pattern from your examples.
print("=" * 70)
print("TECHNIQUE 2: FEW-SHOT (2-3 examples)")
print("=" * 70)

few_shot_prompt = """Classify each review as POSITIVE, NEGATIVE, or NEUTRAL.

Review: "Absolutely love this phone, best purchase ever!"
Classification: POSITIVE

Review: "It stopped working after 2 days. Terrible quality."
Classification: NEGATIVE

Review: "It's okay, nothing special but does the job."
Classification: NEUTRAL

Review: "The laptop arrived on time but the battery life is disappointing."
Classification:"""

print(few_shot_prompt)
print("\n-> By showing examples, the model understands your exact format.\n")


# ── 3. CHAIN-OF-THOUGHT: Ask the model to think step by step ──────────────
#   Dramatically improves reasoning and math. The model "shows its work."
print("=" * 70)
print("TECHNIQUE 3: CHAIN-OF-THOUGHT")
print("=" * 70)

cot_prompt = """A store has 3 boxes. Each box contains 4 bags. Each bag contains 5 apples.
Some apples are red (60%) and some are green (40%).
How many green apples are there in total?

Think step by step before giving the final answer."""

print(cot_prompt)
print("""
-> Without "think step by step", LLMs often jump to a wrong answer.
  With it, they reason through:
    Step 1: 3 boxes × 4 bags = 12 bags
    Step 2: 12 bags × 5 apples = 60 apples
    Step 3: 60 × 40% = 24 green apples
""")


# ── 4. ROLE-BASED: Tell the model WHO it is ───────────────────────────────
#   Changes the tone, depth, and focus of the response.
print("=" * 70)
print("TECHNIQUE 4: ROLE-BASED PROMPTING")
print("=" * 70)

role_prompt_beginner = """You are a friendly teacher explaining to a 10-year-old.
Explain what an API is."""

role_prompt_expert = """You are a senior software architect with 20 years of experience.
Explain what an API is, including design patterns and trade-offs."""

print("PROMPT A (for beginners):")
print(role_prompt_beginner)
print("\nPROMPT B (for experts):")
print(role_prompt_expert)
print("\n-> Same question, completely different answers based on the role!\n")


# ── 5. STRUCTURED OUTPUT: Tell the model WHAT FORMAT you want ─────────────
#   Essential for building apps that need to parse the LLM's response.
print("=" * 70)
print("TECHNIQUE 5: STRUCTURED OUTPUT (JSON)")
print("=" * 70)

structured_prompt = """Extract the following information from this text and return it as JSON.

Text: "John Smith ordered 3 units of the Pro Wireless Mouse ($29.99 each)
to be shipped to 42 Oak Street, Boston, MA 02108."

Return a JSON object with these exact keys:
- customer_name
- product
- quantity
- unit_price
- shipping_address

Respond with ONLY the JSON, no other text."""

print(structured_prompt)
print("""
-> Expected output:
  {
    "customer_name": "John Smith",
    "product": "Pro Wireless Mouse",
    "quantity": 3,
    "unit_price": 29.99,
    "shipping_address": "42 Oak Street, Boston, MA 02108"
  }
-> Your code can then parse this JSON reliably!
""")


# ── 6. RAG-STYLE: Provide context documents ───────────────────────────────
#   Give the model specific information to base its answer on.
#   This reduces hallucinations because it answers from YOUR data.
print("=" * 70)
print("TECHNIQUE 6: RAG (Retrieval-Augmented Generation)")
print("=" * 70)

rag_prompt = """Answer the question based ONLY on the following context.
If the answer is not in the context, say "I don't have this information."

Context:
---
Company Policy Document (Updated January 2025):
- Annual leave: Full-time employees receive 22 days per year.
- Sick leave: Up to 10 days per year with a doctor's note.
- Remote work: Allowed 2 days per week, must be approved by manager.
- Overtime: Paid at 1.5x rate for hours beyond 40/week.
---

Question: How many remote work days are allowed per week?

Answer:"""

print(rag_prompt)
print("""
-> The model answers from the provided context, not from "memory."
  This is the core pattern behind RAG systems (see Example 7).
""")


# ── BONUS: A practical "mega-prompt" combining multiple techniques ─────────
print("=" * 70)
print("BONUS: COMBINED TECHNIQUES (real-world prompt)")
print("=" * 70)

combined_prompt = """You are a senior data analyst at a tech company.  ← (Role)

Given the following sales data, analyze the trends:  ← (Context/RAG)

Q1 2024: $1.2M
Q2 2024: $1.8M
Q3 2024: $1.5M
Q4 2024: $2.3M

Please:
1. Think through the analysis step by step  ← (Chain-of-thought)
2. Identify the best and worst quarters
3. Calculate the year-over-year growth trend

Return your analysis as JSON with keys:  ← (Structured output)
- best_quarter
- worst_quarter
- total_revenue
- average_quarterly
- trend_summary (one sentence)"""

print(combined_prompt)
print("\n-> Combines role + context + CoT + structured output for best results!\n")

print("""
SUMMARY
-------
1. Zero-Shot:    Just ask. Simple but less reliable for complex tasks.
2. Few-Shot:     Give examples. Much more reliable and consistent.
3. Chain-of-Thought: "Think step by step." Essential for reasoning/math.
4. Role-Based:   "You are a ___." Controls tone and expertise level.
5. Structured:   "Return as JSON." Essential for app integration.
6. RAG:          Provide context docs. Reduces hallucinations.

Best practice: Combine techniques! Most real-world prompts use 2-3 together.
""")
