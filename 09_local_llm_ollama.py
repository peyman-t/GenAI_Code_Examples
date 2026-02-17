"""
=============================================================================
EXAMPLE 9 — Running a Local LLM with Ollama
=============================================================================
Lecture reference: Chapter 15 (Tools & Platforms)

KEY IDEA:
  You can run powerful LLMs on your own computer — no internet, no API key,
  no cost. Ollama makes this incredibly easy:

    1. Install Ollama from ollama.com
    2. Run:  ollama run llama3.2
    3. That's it — you have a local ChatGPT-like model!

  From Python, you can talk to Ollama via its REST API using the `requests`
  library (no special SDK needed), or use the official `ollama` Python package.

  This example shows BOTH approaches.

PREREQUISITES:
  1. Install Ollama:  https://ollama.com/download
  2. Pull a model:    ollama pull llama3.2   (or phi4, mistral, gemma2, etc.)
  3. Ollama runs in the background on http://localhost:11434

Requirements:  pip install requests ollama
=============================================================================
"""

import json

# ============================================================================
# METHOD 1: Using the `requests` library (no extra packages needed)
# ============================================================================
#   Ollama exposes a simple REST API on localhost:11434
#   This works with ANY programming language that can make HTTP requests.

print("=" * 70)
print("METHOD 1: Using `requests` (works with any HTTP client)")
print("=" * 70)

try:
    import requests

    # ── Simple chat completion ──────────────────────────────────────
    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "llama3.2",       # which model to use
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Keep answers short."
                },
                {
                    "role": "user",
                    "content": "What is Python? Answer in 2 sentences."
                }
            ],
            "stream": False,           # get the full response at once
        }
    )

    if response.status_code == 200:
        data = response.json()
        answer = data["message"]["content"]
        print(f"\nQuestion: What is Python?")
        print(f"Answer:   {answer}\n")

        # Show some metadata
        total_duration = data.get("total_duration", 0) / 1e9  # nanoseconds to seconds
        print(f"  Model: {data.get('model')}")
        print(f"  Time:  {total_duration:.1f} seconds")
    else:
        print(f"  Error: {response.status_code} — {response.text}")

except requests.exceptions.ConnectionError:
    print("\n  ⚠️  Cannot connect to Ollama. Make sure it's running!")
    print("     Install: https://ollama.com/download")
    print("     Then run: ollama pull llama3.2")
    print("     Ollama should be running on http://localhost:11434")
except ImportError:
    print("  pip install requests")

print()


# ============================================================================
# METHOD 2: Using the official `ollama` Python package
# ============================================================================
#   Cleaner syntax, feels more like using the OpenAI/Anthropic SDKs.
#   Install: pip install ollama

print("=" * 70)
print("METHOD 2: Using the `ollama` Python package")
print("=" * 70)

try:
    import ollama

    # ── Simple chat ─────────────────────────────────────────────────
    response = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system", "content": "You are a helpful coding tutor."},
            {"role": "user", "content": "Write a Python function that reverses a string. Keep it simple."},
        ]
    )

    print(f"\nQuestion: Write a Python function that reverses a string.")
    print(f"Answer:\n{response['message']['content']}\n")

except Exception as e:
    print(f"\n  ⚠️  Could not use ollama package: {e}")
    print("     Install: pip install ollama")
    print("     Make sure Ollama is running: ollama pull llama3.2")

print()


# ============================================================================
# METHOD 3: Multi-turn conversation (with memory)
# ============================================================================
print("=" * 70)
print("METHOD 3: Multi-turn conversation")
print("=" * 70)
print("""
Just like with cloud APIs, local LLMs have NO memory between calls.
You manage the conversation history yourself by passing all previous
messages each time.
""")

try:
    import ollama

    # Build up a conversation
    history = []

    # Turn 1
    history.append({"role": "user", "content": "My name is Alice and I like cats."})
    response = ollama.chat(model="llama3.2", messages=history)
    assistant_msg = response["message"]["content"]
    history.append({"role": "assistant", "content": assistant_msg})
    print(f"User:      My name is Alice and I like cats.")
    print(f"Assistant: {assistant_msg}\n")

    # Turn 2 — the model should remember the name because we sent history
    history.append({"role": "user", "content": "What's my name and what do I like?"})
    response = ollama.chat(model="llama3.2", messages=history)
    assistant_msg = response["message"]["content"]
    print(f"User:      What's my name and what do I like?")
    print(f"Assistant: {assistant_msg}\n")

    print("→ The model 'remembers' because we sent the full conversation history!")

except Exception as e:
    print(f"  ⚠️  Skipped: {e}")

print()


# ============================================================================
# METHOD 4: Streaming responses (token by token)
# ============================================================================
print("=" * 70)
print("METHOD 4: Streaming (see words appear one by one)")
print("=" * 70)

try:
    import ollama

    print("\nQuestion: Explain what an API is in simple terms.\n")
    print("Streaming response: ", end="", flush=True)

    stream = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": "Explain what an API is in 3 sentences. Be simple."}],
        stream=True,  # ← this enables streaming!
    )

    for chunk in stream:
        # Each chunk contains a small piece of the response
        token = chunk["message"]["content"]
        print(token, end="", flush=True)  # print without newline

    print("\n\n→ Streaming gives a much better user experience!")

except Exception as e:
    print(f"\n  ⚠️  Skipped: {e}")

print()


# ============================================================================
# METHOD 5: Structured JSON output
# ============================================================================
print("=" * 70)
print("METHOD 5: Getting JSON output from a local model")
print("=" * 70)

try:
    import ollama

    response = ollama.chat(
        model="llama3.2",
        messages=[{
            "role": "user",
            "content": """Extract info from this text and return ONLY valid JSON.

Text: "The Eiffel Tower is 330 meters tall, located in Paris, France. It was built in 1889."

Return JSON with keys: name, height_meters, city, country, year_built.
Respond with ONLY the JSON object, no other text."""
        }],
        format="json",  # ← Ollama can enforce JSON output!
    )

    result = json.loads(response["message"]["content"])
    print(f"\nExtracted JSON:")
    print(json.dumps(result, indent=2))
    print(f"\nAccess fields: result['name'] = {result.get('name', 'N/A')}")

except Exception as e:
    print(f"\n  ⚠️  Skipped: {e}")
    print("""  Expected output:
  {
    "name": "Eiffel Tower",
    "height_meters": 330,
    "city": "Paris",
    "country": "France",
    "year_built": 1889
  }""")


print("""

SUMMARY
-------
Ollama lets you run LLMs locally — free, private, no internet needed.

Setup:
  1. Install from ollama.com
  2. ollama pull llama3.2  (downloads the model, ~2GB)
  3. Now use it from Python with `requests` or `ollama` package

Good starter models (sorted by size):
  - phi4          (~2GB)   — Microsoft, great for laptops
  - llama3.2      (~2GB)   — Meta, solid all-rounder
  - mistral       (~4GB)   — Fast, good reasoning
  - gemma2:9b     (~5GB)   — Google, strong on code

The API is very similar to OpenAI/Anthropic, so your code is easily portable!
""")
