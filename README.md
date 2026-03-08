# finetune_finance

Supervised fine-tuning of OpenAI models for stock price direction prediction.

Given market data (price history, RSI, volume, EPS surprise, news), the model predicts whether the next trading day's price will go **UP**, **DOWN**, or **FLAT**, with a brief explanation.

## Project Structure

```
finetune_finance/
├── create_dataset.py   # Generate dummy JSONL training data
├── fine_tune.py        # Upload data and launch fine-tuning job
├── predict.py          # Run inference with the fine-tuned model
├── .env.example        # API key template
└── data/
    ├── training.jsonl   # 180 training examples
    └── validation.jsonl # 20 validation examples
```

## Input / Output Format

**Input (user message)**
```
Ticker: TSM
Last 5 closes: [152.3, 154.1, 151.8, 155.2, 157.0]
RSI(14): 62.4
Price vs MA5: +1.85%
Volume change (vs 20d avg): +18.0%
EPS surprise: +5.2%
Latest news: TSMC reports record Q4 revenue, AI chip demand surges
```

**Output (assistant message)**
```
Direction: UP
Reasoning: RSI is not overbought; EPS beat consensus by 5.2%.
```

## Setup

**1. Clone and install dependencies**
```bash
git clone https://github.com/muchan23/finetune_finance.git
cd finetune_finance
pip install openai python-dotenv
```

**2. Set your OpenAI API key**
```bash
cp .env.example .env
# Edit .env and paste your key
OPENAI_API_KEY=sk-...
```

## Usage

**Step 1: Generate training data**
```bash
python create_dataset.py
# → data/training.jsonl (180 examples)
# → data/validation.jsonl (20 examples)
```

**Step 2: Upload and start fine-tuning**
```bash
python fine_tune.py
# Uploads data, creates a fine-tuning job, and polls until completion.
# Saves the resulting model ID to data/model_id.txt.
```

**Step 3: Run inference**
```bash
python predict.py
# Loads model ID from data/model_id.txt and runs a sample prediction.
```

## Model

- **Base model**: `gpt-4.1-nano-2025-04-14`
- **Method**: Supervised fine-tuning (SFT)
- **Training data**: 180 examples with UP / DOWN / FLAT labels

## Notes

- `.env` and `data/model_id.txt` are excluded from version control via `.gitignore`
- Replace the dummy data in `create_dataset.py` with real market data for production use
- Fine-tuning typically takes 10–30 minutes depending on dataset size
