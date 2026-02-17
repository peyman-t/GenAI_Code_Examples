"""
=============================================================================
EXAMPLE 3 — Sampling Strategies: How LLMs Pick the Next Word
=============================================================================
Lecture reference: Chapter 7 (LLMs — Tokenization & Sampling)

KEY IDEA:
  An LLM predicts a PROBABILITY for every possible next word.
  But how does it CHOOSE which word to actually use?
  That's where sampling strategies come in:

    - Greedy:      Always pick the most likely word. Safe but boring/repetitive.
    - Temperature: Controls randomness. Low = focused, High = creative/wild.
    - Top-k:       Only consider the k most likely words, ignore the rest.
    - Top-p:       Consider the smallest set of words whose probabilities add up to p.

  This example simulates these strategies with a toy vocabulary so you can
  SEE how each one changes the output.

Requirements:  pip install matplotlib numpy
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

# ── 1. Simulate an LLM's prediction ────────────────────────────────────────
#   Imagine the model has just read "The cat sat on the" and now predicts
#   probabilities for the next word. These are FAKE probabilities for demo.

words = ["mat",  "floor", "roof",  "dog",  "moon",  "table", "chair", "pizza"]
# Raw scores (logits) that the model outputs before converting to probabilities:
logits = np.array([5.0,    3.5,     2.0,     1.5,    0.5,     0.3,     0.1,    -1.0])

# Convert logits to probabilities using softmax (don't worry about the math,
# just know: higher logit = higher probability)
def softmax(logits, temperature=1.0):
    """Convert raw scores to probabilities. Temperature controls spread."""
    scaled = logits / temperature  # divide by temperature BEFORE softmax
    exp_vals = np.exp(scaled - np.max(scaled))  # subtract max for numerical stability
    return exp_vals / exp_vals.sum()

probs = softmax(logits)

print("The model read: 'The cat sat on the ___'\n")
print("Word probabilities (what the model thinks):")
for w, p in zip(words, probs):
    bar = "#" * int(p * 50)
    print(f"  {w:>8s}  {p:.1%}  {bar}")
print()


# ── 2. GREEDY: Always pick the highest probability ─────────────────────────
#   Simple but produces repetitive, "safe" text.
greedy_pick = words[np.argmax(probs)]
print(f"GREEDY picks: '{greedy_pick}' (always the most likely)\n")


# ── 3. TEMPERATURE: Control how "spread out" the probabilities are ──────────
#   Low temperature (0.2)  -> probabilities become very peaked -> safe choices
#   Temperature 1.0        -> original probabilities (default)
#   High temperature (2.0) -> probabilities become more equal -> wild/creative
temperatures = [0.2, 0.7, 1.0, 2.0]

print("TEMPERATURE - how it changes the probability distribution:")
print("-" * 60)
for temp in temperatures:
    temp_probs = softmax(logits, temperature=temp)
    top_word = words[np.argmax(temp_probs)]
    top_prob = temp_probs.max()
    label = ""
    if temp < 0.5:
        label = " (very focused - almost greedy)"
    elif temp < 1.0:
        label = " (slightly focused)"
    elif temp == 1.0:
        label = " (default / neutral)"
    else:
        label = " (creative / random)"

    print(f"  temp={temp}  -> top word '{top_word}' at {top_prob:.1%}{label}")
print()


# ── 4. TOP-K: Only consider the top k most likely words ────────────────────
#   Removes the "long tail" of unlikely words so the model can't say
#   something completely random like "pizza" after "The cat sat on the".
def top_k_filter(probs, k):
    """Zero out all but the top-k probabilities, then re-normalize."""
    filtered = probs.copy()
    # Find indices of words NOT in the top k
    cutoff_indices = np.argsort(probs)[:-k]
    filtered[cutoff_indices] = 0
    return filtered / filtered.sum()  # re-normalize so they sum to 1

print("TOP-K - only consider the k most likely words:")
for k in [2, 4, 8]:
    topk_probs = top_k_filter(probs, k)
    allowed = [f"{w}({p:.0%})" for w, p in zip(words, topk_probs) if p > 0]
    print(f"  k={k}  -> allowed words: {', '.join(allowed)}")
print()


# ── 5. TOP-P (Nucleus Sampling): Adaptive cutoff ───────────────────────────
#   Instead of fixing k, include the smallest set of words whose total
#   probability reaches p. This adapts: if the model is very confident,
#   fewer words are included. If uncertain, more words are included.
def top_p_filter(probs, p):
    """Keep the smallest set of words whose cumulative probability >= p."""
    sorted_indices = np.argsort(probs)[::-1]  # highest probability first
    sorted_probs = probs[sorted_indices]
    cumulative = np.cumsum(sorted_probs)

    # Find where cumulative probability first exceeds p
    cutoff = np.searchsorted(cumulative, p) + 1

    # Zero out words below the cutoff
    filtered = np.zeros_like(probs)
    filtered[sorted_indices[:cutoff]] = probs[sorted_indices[:cutoff]]
    return filtered / filtered.sum()

print("TOP-P (nucleus) - adaptive: include words until cumulative prob >= p:")
for p_val in [0.5, 0.8, 0.95]:
    topp_probs = top_p_filter(probs, p_val)
    allowed = [f"{w}({pr:.0%})" for w, pr in zip(words, topp_probs) if pr > 0]
    print(f"  p={p_val}  -> {len(allowed)} words included: {', '.join(allowed)}")
print()


# ── 6. Visual comparison ───────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# Temperature comparison
for ax, temp, title in [
    (axes[0,0], 0.2, 'Temperature = 0.2\n(very focused)'),
    (axes[0,1], 2.0, 'Temperature = 2.0\n(very creative)'),
]:
    temp_probs = softmax(logits, temperature=temp)
    colors = ['#2196F3' if p == max(temp_probs) else '#90CAF9' for p in temp_probs]
    ax.barh(words, temp_probs, color=colors)
    ax.set_xlim(0, 1)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('Probability')

# Top-k and Top-p comparison
topk_probs = top_k_filter(probs, 3)
colors = ['#4CAF50' if p > 0 else '#E0E0E0' for p in topk_probs]
axes[1,0].barh(words, topk_probs, color=colors)
axes[1,0].set_xlim(0, 1)
axes[1,0].set_title('Top-k (k=3)\n(only 3 words allowed)', fontsize=12, fontweight='bold')
axes[1,0].set_xlabel('Probability')

topp_probs = top_p_filter(probs, 0.8)
colors = ['#FF9800' if p > 0 else '#E0E0E0' for p in topp_probs]
axes[1,1].barh(words, topp_probs, color=colors)
axes[1,1].set_xlim(0, 1)
axes[1,1].set_title('Top-p (p=0.8)\n(smallest set adding to 80%)', fontsize=12, fontweight='bold')
axes[1,1].set_xlabel('Probability')

plt.suptitle('"The cat sat on the ___" - How Sampling Strategies Change the Choices',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('03_sampling_strategies.png', dpi=100)
plt.show()
print("✅ Saved plot as 03_sampling_strategies.png")

print("""
SUMMARY
-------
Greedy:       Always pick the top word. Safe but repetitive.
Temperature:  Low -> focused (factual). High -> creative (risky).
Top-k:        Only consider top k words. Simple but fixed.
Top-p:        Adaptive — picks just enough words to cover p% probability.

In practice, LLMs often combine these:
  e.g., temperature=0.7 + top_p=0.9 is a common default.
""")
