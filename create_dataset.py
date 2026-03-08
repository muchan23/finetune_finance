"""
create_dataset.py
Generates a JSONL training dataset for stock price direction prediction.

Each example contains:
  - user:      market context (price history, technicals, news headline)
  - assistant: direction label (UP / DOWN / FLAT) with reasoning

Output: data/training.jsonl
"""

import json
import random
import math
import os

os.makedirs("data", exist_ok=True)

SYSTEM_PROMPT = (
    "You are a financial analyst. "
    "Given market data and news, predict the next-day stock price direction "
    "and briefly explain your reasoning."
)


def compute_rsi(prices: list[float], period: int = 14) -> float:
    if len(prices) < period + 1:
        return 50.0
    deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    gains = [d for d in deltas if d > 0]
    losses = [-d for d in deltas if d < 0]
    avg_gain = sum(gains[-period:]) / period if gains else 0.0
    avg_loss = sum(losses[-period:]) / period if losses else 1e-9
    rs = avg_gain / avg_loss
    return round(100 - (100 / (1 + rs)), 2)


def make_example(
    ticker: str,
    prices: list[float],
    volume_change_pct: float,
    eps_surprise_pct: float,
    news: str,
    actual_next_return: float,
) -> dict:
    rsi = compute_rsi(prices)
    ma5 = round(sum(prices[-5:]) / 5, 2)
    current = prices[-1]
    price_vs_ma5 = round((current - ma5) / ma5 * 100, 2)

    # Label
    if actual_next_return > 0.5:
        direction = "UP"
    elif actual_next_return < -0.5:
        direction = "DOWN"
    else:
        direction = "FLAT"

    user_content = (
        f"Ticker: {ticker}\n"
        f"Last 5 closes: {[round(p, 2) for p in prices[-5:]]}\n"
        f"RSI(14): {rsi}\n"
        f"Price vs MA5: {price_vs_ma5:+.2f}%\n"
        f"Volume change (vs 20d avg): {volume_change_pct:+.1f}%\n"
        f"EPS surprise: {eps_surprise_pct:+.1f}%\n"
        f"Latest news: {news}\n\n"
        "Predict the next trading day's price direction (UP / DOWN / FLAT) "
        "and explain your reasoning."
    )

    # Build a plausible reasoning string
    reasons = []
    if direction == "UP":
        if rsi < 70:
            reasons.append("RSI is not overbought")
        if eps_surprise_pct > 0:
            reasons.append(f"EPS beat consensus by {eps_surprise_pct:.1f}%")
        if price_vs_ma5 > 0:
            reasons.append("price is trading above the 5-day MA")
        if volume_change_pct > 0:
            reasons.append("volume is elevated, suggesting buying interest")
    elif direction == "DOWN":
        if rsi > 70:
            reasons.append("RSI signals overbought conditions")
        if eps_surprise_pct < 0:
            reasons.append(f"EPS missed consensus by {abs(eps_surprise_pct):.1f}%")
        if price_vs_ma5 < 0:
            reasons.append("price is below the 5-day MA")
        if volume_change_pct < 0:
            reasons.append("volume is declining, indicating weak demand")
    else:
        reasons.append("mixed signals with no clear directional bias")

    reason_str = "; ".join(reasons) if reasons else "indicators are neutral"
    assistant_content = (
        f"Direction: {direction}\n"
        f"Reasoning: {reason_str.capitalize()}."
    )

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def simulate_prices(base: float, n: int, trend: float = 0.0) -> list[float]:
    prices = [base]
    for _ in range(n - 1):
        change = random.gauss(trend, 0.015)
        prices.append(round(prices[-1] * (1 + change), 2))
    return prices


NEWS_TEMPLATES = {
    "UP": [
        "{ticker} reports record quarterly revenue, beats analyst estimates",
        "{ticker} raises full-year guidance on strong demand",
        "Analysts upgrade {ticker} citing improved margin outlook",
        "{ticker} announces share buyback program worth $2B",
        "{ticker} wins major government contract, stock rallies",
    ],
    "DOWN": [
        "{ticker} misses Q3 earnings, cuts annual forecast",
        "Regulatory probe launched into {ticker}'s pricing practices",
        "{ticker} CFO resigns unexpectedly, shares fall",
        "{ticker} warns of supply chain disruptions in H2",
        "Analyst downgrades {ticker} on valuation concerns",
    ],
    "FLAT": [
        "{ticker} in-line with expectations; guidance unchanged",
        "No material news for {ticker} today",
        "{ticker} holds investor day; reaffirms prior targets",
        "Mixed broker opinions on {ticker} following sector data",
        "{ticker} completes previously announced acquisition",
    ],
}

TICKERS = ["TSM", "NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "ASML", "INTC"]

random.seed(42)

examples = []
for _ in range(200):
    ticker = random.choice(TICKERS)
    direction = random.choice(["UP", "DOWN", "FLAT"])

    trend = {"UP": 0.003, "DOWN": -0.003, "FLAT": 0.0}[direction]
    prices = simulate_prices(random.uniform(80, 500), 20, trend)

    actual_return = {
        "UP": random.uniform(0.6, 3.0),
        "DOWN": random.uniform(-3.0, -0.6),
        "FLAT": random.uniform(-0.4, 0.4),
    }[direction]

    volume_change = random.uniform(-30, 60) if direction == "UP" else random.uniform(-50, 20)
    eps_surprise = random.uniform(2, 15) if direction == "UP" else random.uniform(-15, -2) if direction == "DOWN" else random.uniform(-2, 2)
    news = random.choice(NEWS_TEMPLATES[direction]).format(ticker=ticker)

    examples.append(make_example(ticker, prices, volume_change, eps_surprise, news, actual_return))

# Split 90/10 train/validation
random.shuffle(examples)
split = int(len(examples) * 0.9)
train_data = examples[:split]
val_data = examples[split:]

with open("data/training.jsonl", "w") as f:
    for ex in train_data:
        f.write(json.dumps(ex) + "\n")

with open("data/validation.jsonl", "w") as f:
    for ex in val_data:
        f.write(json.dumps(ex) + "\n")

print(f"Training examples : {len(train_data)}")
print(f"Validation examples: {len(val_data)}")
print("Saved to data/training.jsonl and data/validation.jsonl")
