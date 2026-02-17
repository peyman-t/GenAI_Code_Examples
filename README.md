# Generative AI & LLMs — Code Examples

**Course:** Artificial Intelligence — 3rd Year BSc IT  
**Topic:** Generative AI (Lecture Companion Code)

---

## Overview

8 easy-to-follow Python examples that cover the key applied topics from the Generative AI lecture. Designed for IT students without a strong math background — focused on **understanding concepts through code**, not on complex formulas.

---

## The Examples

| # | File | Lecture Chapter | What You'll Learn |
|---|------|----------------|-------------------|
| 1 | `01_generative_vs_discriminative.py` | Ch. 2 | The difference between classifying and generating |
| 2 | `02_autoencoder_mnist.py` | Ch. 4 | How autoencoders compress and reconstruct images |
| 3 | `03_sampling_strategies.py` | Ch. 7 | How LLMs pick the next word (temperature, top-k, top-p) |
| 4 | `04_prompt_engineering.py` | Ch. 9 | 6 prompting techniques with ready-to-use templates |
| 5 | `05_working_with_apis.py` | Ch. 10 | How to call Claude and GPT APIs from Python |
| 6 | `06_embeddings_and_similarity.py` | Ch. 10 & 13 | Text embeddings, cosine similarity, semantic search |
| 7 | `07_simple_rag.py` | Ch. 13 | Build a complete RAG system from scratch |
| 8 | `08_evaluation_metrics.py` | Ch. 11 | BLEU, ROUGE, and semantic similarity explained |

---

## Setup

```bash
# Install all dependencies at once
pip install numpy matplotlib scikit-learn torch torchvision \
            sentence-transformers rouge-score nltk anthropic openai
```

**API keys** (only needed for examples 5 and 7):
```bash
export ANTHROPIC_API_KEY="sk-ant-..."   # Get from console.anthropic.com
export OPENAI_API_KEY="sk-..."          # Get from platform.openai.com
```

Examples 1–4, 6, and 8 work fully **without any API key**.

---

## Suggested Teaching Order

1. **Start with the big picture** → Example 1 (generative vs. discriminative)
2. **Show how models learn** → Example 2 (autoencoder — visual and hands-on)
3. **How LLMs work in practice** → Example 3 (sampling) → Example 4 (prompting)
4. **Building real applications** → Example 5 (APIs) → Example 6 (embeddings) → Example 7 (RAG)
5. **How do we know if it's good?** → Example 8 (evaluation metrics)

---

## What's NOT Included (and Why)

Some topics from the lecture are best understood conceptually rather than through code for this audience:

- **VAE (full version):** Requires KL divergence math. Example 2 teaches the core idea with a plain autoencoder.
- **GAN training:** Unstable, hard to debug, and results take long to appear. Best shown via pre-made demos.
- **Self-attention from scratch:** Matrix math intensive. Better explained with the lecture diagrams.
- **Positional encoding:** Sine/cosine formulas — conceptual understanding from slides is sufficient.
- **Diffusion process:** Many denoising steps, complex loss function. Best shown with visual demos.

The lecture slides cover these topics well at the conceptual level.
