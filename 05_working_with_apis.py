"""
=============================================================================
EXAMPLE 5 — Working with LLM APIs (Anthropic Claude & OpenAI GPT)
=============================================================================
Lecture reference: Chapter 10 (Working with APIs)

KEY IDEA:
  LLMs like ChatGPT and Claude are accessed via APIs (Application Programming
  Interfaces). You send a request with your prompt, and get back a response.

  Key concepts:
    - API Key:    Your secret password to access the service.
    - Messages:   A list of messages (conversation history).
    - System prompt: Instructions that set the model's behavior.
    - Temperature: Controls creativity (0 = deterministic, 1 = creative).
    - Max tokens: Limits response length (and cost).

  ⚠️ TO RUN THIS: You need an API key from Anthropic or OpenAI.
     Get one at: https://console.anthropic.com or https://platform.openai.com
     Then set it as an environment variable (see below).

Requirements:  pip install anthropic openai
=============================================================================
"""

import os

# ============================================================================
# PART A: Using the Anthropic (Claude) API
# ============================================================================
print("=" * 70)
print("PART A: ANTHROPIC CLAUDE API")
print("=" * 70)

# Step 1: Set your API key as an environment variable (NEVER hardcode it!)
#   In your terminal:  export ANTHROPIC_API_KEY="sk-ant-..."
#   Or for testing:    os.environ["ANTHROPIC_API_KEY"] = "sk-ant-..."

try:
    from anthropic import Anthropic

    client = Anthropic()  # automatically reads ANTHROPIC_API_KEY from environment

    # Step 2: Send a simple message
    response = client.messages.create(
        model="claude-sonnet-4-20250514",  # which Claude model to use
        max_tokens=200,                     # limit response length
        temperature=0.7,                    # 0 = focused, 1 = creative

        # System prompt: sets the model's role and behavior
        system="You are a helpful programming tutor. Give short, clear answers.",

        # Messages: the conversation history
        messages=[
            {"role": "user", "content": "What is an API? Explain in 2 sentences."}
        ]
    )

    print("\nClaude's response:")
    print(response.content[0].text)
    print(f"\nTokens used: {response.usage.input_tokens} input + "
          f"{response.usage.output_tokens} output")

except Exception as e:
    print(f"\n⚠️  Could not connect to Claude API: {e}")
    print("   Set ANTHROPIC_API_KEY environment variable to try this.")

print()


# ============================================================================
# PART B: Using the OpenAI (GPT) API
# ============================================================================
print("=" * 70)
print("PART B: OPENAI GPT API")
print("=" * 70)

# Same concept, slightly different syntax
try:
    from openai import OpenAI

    client_oai = OpenAI()  # reads OPENAI_API_KEY from environment

    response_oai = client_oai.chat.completions.create(
        model="gpt-4o-mini",        # cheaper model, good for demos
        max_tokens=200,
        temperature=0.7,
        messages=[
            # System message sets behavior (same idea as Claude's system prompt)
            {"role": "system", "content": "You are a helpful programming tutor."},
            {"role": "user",   "content": "What is an API? Explain in 2 sentences."}
        ]
    )

    print("\nGPT's response:")
    print(response_oai.choices[0].message.content)

except Exception as e:
    print(f"\n⚠️  Could not connect to OpenAI API: {e}")
    print("   Set OPENAI_API_KEY environment variable to try this.")

print()


# ============================================================================
# PART C: Multi-turn Conversation (works with either API)
# ============================================================================
print("=" * 70)
print("PART C: MULTI-TURN CONVERSATION")
print("=" * 70)
print("""
KEY CONCEPT: LLMs have NO memory between API calls!
You must send the FULL conversation history every time.
""")

# This is how conversation history works — it's just a growing list:
conversation = [
    {"role": "user",      "content": "My name is Alice. I'm learning Python."},
    {"role": "assistant", "content": "Nice to meet you, Alice! Python is great."},
    {"role": "user",      "content": "What's my name and what am I learning?"},
    # The model can answer because we sent the full history ↑
]

print("Conversation history sent to the API:")
for msg in conversation:
    print(f"  [{msg['role']:>10}]: {msg['content']}")

print("""
-> Without the history, the model would NOT know your name.
  Each API call is independent — YOU manage the memory.
""")

try:
    from anthropic import Anthropic
    client = Anthropic()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=100,
        messages=conversation
    )
    print(f"Claude's answer: {response.content[0].text}")
except Exception:
    print("(Skipped live demo — no API key set)")

print()


# ============================================================================
# PART D: Structured Output (JSON) via API
# ============================================================================
print("=" * 70)
print("PART D: GETTING STRUCTURED (JSON) OUTPUT")
print("=" * 70)

# This is essential for building real applications!
structured_prompt = """Extract info from this text and return ONLY valid JSON.

Text: "Marie Curie was born on November 7, 1867 in Warsaw, Poland.
She won two Nobel Prizes: Physics (1903) and Chemistry (1911)."

Return JSON with keys: name, birth_date, birth_place, awards (list)"""

print(f"Prompt:\n{structured_prompt}\n")

try:
    import json
    from anthropic import Anthropic
    client = Anthropic()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=200,
        messages=[{"role": "user", "content": structured_prompt}]
    )
    text = response.content[0].text
    # Parse the JSON response so we can use it in our code
    data = json.loads(text)
    print("Parsed JSON response:")
    print(json.dumps(data, indent=2))
    print(f"\nNow we can use it in code: data['name'] = {data.get('name')}")
except Exception as e:
    print(f"(Skipped live demo — {e})")
    print("""Expected output:
  {
    "name": "Marie Curie",
    "birth_date": "November 7, 1867",
    "birth_place": "Warsaw, Poland",
    "awards": ["Physics (1903)", "Chemistry (1911)"]
  }""")

print("""
SUMMARY
-------
1. API Key:          Your secret password. NEVER put it in code — use env variables.
2. System Prompt:    Sets the model's role and behavior.
3. Messages:         A list of user/assistant messages (full conversation history).
4. Temperature:      0 = deterministic, 1 = creative.
5. Max Tokens:       Limits response length and cost.
6. No Memory:        You must send full history each time.
7. Structured Output: Ask for JSON -> parse it -> use it in your app.

Anthropic docs:  https://docs.anthropic.com
OpenAI docs:     https://platform.openai.com/docs
""")
