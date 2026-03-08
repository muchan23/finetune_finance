"""
predict.py
Run inference using the fine-tuned stock prediction model.

Usage:
  export OPENAI_API_KEY=sk-...
  python predict.py

The fine-tuned model ID is read from data/model_id.txt (written by fine_tune.py).
You can also set it manually: MODEL_ID = "ft:gpt-4.1-nano-2025-04-14:..."
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# ── Load model ID ─────────────────────────────────────────────────────────────

MODEL_ID_FILE = "data/model_id.txt"
if os.path.exists(MODEL_ID_FILE):
    with open(MODEL_ID_FILE) as f:
        MODEL_ID = f.read().strip()
else:
    raise FileNotFoundError(
        "data/model_id.txt not found. Run fine_tune.py first, "
        "or set MODEL_ID manually in this script."
    )

print(f"Using model: {MODEL_ID}\n")

SYSTEM_PROMPT = (
    "You are a financial analyst. "
    "Given market data and news, predict the next-day stock price direction "
    "and briefly explain your reasoning."
)

# ── Example input ─────────────────────────────────────────────────────────────
# Replace this with real data from your pipeline.

example_input = """Ticker: TSM
Last 5 closes: [152.3, 154.1, 151.8, 155.2, 157.0]
RSI(14): 62.4
Price vs MA5: +1.85%
Volume change (vs 20d avg): +18.0%
EPS surprise: +5.2%
Latest news: TSMC reports record Q4 revenue, AI chip demand surges

Predict the next trading day's price direction (UP / DOWN / FLAT) and explain your reasoning."""

# ── Inference ─────────────────────────────────────────────────────────────────

response = client.chat.completions.create(
    model=MODEL_ID,
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": example_input},
    ],
    temperature=0.0,
)

print("=== Prediction ===")
print(response.choices[0].message.content)
