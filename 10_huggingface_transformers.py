"""
=============================================================================
EXAMPLE 10 — Hugging Face Transformers: AI in 3 Lines of Code
=============================================================================
Lecture reference: Chapter 15 (Tools & Platforms — Hugging Face)

KEY IDEA:
  Hugging Face's `transformers` library lets you use powerful pre-trained
  AI models with just a few lines of Python. The `pipeline()` function
  is the easiest way to get started — it handles all the complexity
  (tokenization, model loading, inference) behind the scenes.

  pipeline("task name") -> ready-to-use AI function

  This example shows 5 common tasks you can do RIGHT NOW:
    1. Sentiment analysis (is this text positive or negative?)
    2. Text generation (complete a sentence)
    3. Summarization (make a long text shorter)
    4. Named Entity Recognition (find names, places, etc.)
    5. Zero-shot classification (classify without training)

Requirements:  pip install transformers torch
               (first run downloads models — can be 100MB–500MB each)
=============================================================================
"""

import os
# Suppress TensorFlow info/warning logs and oneDNN messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # 3 = ERROR (suppresses WARNINGS too)
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)  # further suppress TF logs

import warnings
# Suppress specific HF and Future warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

from transformers import pipeline

# ── 1. SENTIMENT ANALYSIS ──────────────────────────────────────────────────
#   Is this text positive, negative, or neutral?
#   Uses: Customer review analysis, social media monitoring, feedback sorting
print("=" * 70)
print("TASK 1: SENTIMENT ANALYSIS")
print("=" * 70)

# This one line downloads and loads a pre-trained model!
sentiment = pipeline("sentiment-analysis")

texts = [
    "I absolutely love this new phone, it's amazing!",
    "The service was terrible and the food was cold.",
    "The movie was okay, nothing special.",
]

print("Analyzing customer reviews:\n")
for text in texts:
    result = sentiment(text)[0]
    emoji = "[POSITIVE]" if result["label"] == "POSITIVE" else "[NEGATIVE]"
    print(f"  {emoji} \"{text}\"")
    print(f"     -> {result['label']} (confidence: {result['score']:.1%})\n")


# ── 2. TEXT GENERATION ─────────────────────────────────────────────────────
#   Complete a sentence or generate text from a prompt.
#   Uses: Creative writing, code completion, chatbots
print("=" * 70)
print("TASK 2: TEXT GENERATION")
print("=" * 70)

generator = pipeline("text-generation", model="gpt2", max_new_tokens=50)

prompt = "Artificial intelligence will change the future by"
result = generator(prompt, num_return_sequences=1)

print(f"\nPrompt: \"{prompt}\"")
print(f"Generated: \"{result[0]['generated_text']}\"\n")
print("Note: GPT-2 is a small, old model (2019). Modern models like")
print("Llama and Mistral produce MUCH better text.\n")


# ── 3. SUMMARIZATION ──────────────────────────────────────────────────────
#   Make a long text shorter while keeping the key information.
#   Uses: News summaries, meeting notes, document processing
print("=" * 70)
print("TASK 3: SUMMARIZATION")
print("=" * 70)

summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

long_text = """
Artificial intelligence has rapidly transformed from a niche research field into
one of the most important technologies of the 21st century. In the last five years
alone, we have seen the emergence of large language models capable of generating
human-quality text, code, and even images. Companies across every industry are
now integrating AI into their products and workflows. The healthcare sector uses
AI for drug discovery and medical imaging. The finance industry employs AI for
fraud detection and algorithmic trading. Education is being transformed by
personalized tutoring systems powered by AI. However, these advances also bring
significant challenges including concerns about bias, job displacement, privacy,
and the environmental cost of training large models. Governments worldwide are
beginning to develop regulatory frameworks to address these issues while still
encouraging innovation.
"""

result = summarizer(long_text, max_length=60, min_length=20)

print(f"\nOriginal: {len(long_text.split())} words")
print(f"Summary:  {result[0]['summary_text']}\n")


# ── 4. NAMED ENTITY RECOGNITION (NER) ─────────────────────────────────────
#   Find and classify names, places, organizations in text.
#   Uses: Information extraction, document analysis, search
print("=" * 70)
print("TASK 4: NAMED ENTITY RECOGNITION (NER)")
print("=" * 70)

ner = pipeline("ner", grouped_entities=True)

text = "Elon Musk founded SpaceX in Hawthorne, California in 2002."
entities = ner(text)

print(f"\nText: \"{text}\"\n")
print("  Entities found:")
for entity in entities:
    label_map = {"PER": "Person", "ORG": "Organization", "LOC": "Location"}
    label = label_map.get(entity["entity_group"], entity["entity_group"])
    print(f"    {entity['word']:.<25s} -> {label} "
          f"(confidence: {entity['score']:.1%})")

print()


# ── 5. ZERO-SHOT CLASSIFICATION ───────────────────────────────────────────
#   Classify text into categories WITHOUT any training examples!
#   You just provide the categories and the model figures it out.
#   Uses: Email routing, content moderation, ticket classification
print("=" * 70)
print("TASK 5: ZERO-SHOT CLASSIFICATION (no training needed!)")
print("=" * 70)

classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

text = "The new MacBook Pro has an incredible battery life and the M3 chip is blazing fast"
labels = ["technology", "sports", "politics", "food", "entertainment"]

result = classifier(text, candidate_labels=labels)

print(f"\nText: \"{text}\"\n")
print("  Classification results:")
for label, score in zip(result["labels"], result["scores"]):
    bar = "#" * int(score * 30)
    print(f"    {label:.<18s} {score:.1%}  {bar}")

print("\n  -> No training data needed! Just provide the category names.\n")


# ── BONUS: See what models are available ───────────────────────────────────
print("=" * 70)
print("BONUS: Finding Models on Hugging Face")
print("=" * 70)

print("""
Browse models at: https://huggingface.co/models

Filter by task:
  - Text Generation     -> GPT-2, Llama, Mistral, Phi
  - Summarization       -> BART, T5, Pegasus
  - Translation         -> Helsinki-NLP, MarianMT
  - Question Answering  -> deepset/roberta, distilbert
  - Image Classification -> google/vit, microsoft/resnet
  - Speech-to-Text      -> openai/whisper

Use any model by name:
  pipeline("task", model="model-name-on-huggingface")

Example:
  pipeline("translation", model="Helsinki-NLP/opus-mt-en-fr")
  -> English to French translation, instantly!
""")


print("""
SUMMARY
-------
Hugging Face transformers gives you access to 800,000+ AI models.

The pipeline() function is the easiest way to start:
  1. sentiment-analysis  -> Is this positive or negative?
  2. text-generation     -> Complete text / generate content
  3. summarization       -> Make long text shorter
  4. ner                 -> Find names, places, organizations
  5. zero-shot-classification -> Classify without training data
  6. translation         -> Translate between languages
  7. question-answering  -> Answer questions from a context

All models download automatically on first use.
Most run fine on a laptop CPU (no GPU needed for inference).

Install: pip install transformers torch
Browse:  https://huggingface.co/models
""")
