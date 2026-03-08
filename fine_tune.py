"""
fine_tune.py
Uploads training data and creates a supervised fine-tuning job on OpenAI.

Steps:
  1. Upload training.jsonl and validation.jsonl
  2. Create a fine-tuning job
  3. Poll until the job completes and print the resulting model ID

Usage:
  export OPENAI_API_KEY=sk-...
  python fine_tune.py
"""

import os
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# ── 1. Upload files ────────────────────────────────────────────────────────────

def upload_file(path: str) -> str:
    print(f"Uploading {path} ...")
    with open(path, "rb") as f:
        response = client.files.create(file=f, purpose="fine-tune")
    print(f"  → file_id: {response.id}")
    return response.id


train_file_id = upload_file("data/training.jsonl")
val_file_id   = upload_file("data/validation.jsonl")

# ── 2. Create fine-tuning job ─────────────────────────────────────────────────

print("\nCreating fine-tuning job ...")
job = client.fine_tuning.jobs.create(
    training_file=train_file_id,
    validation_file=val_file_id,
    model="gpt-4.1-nano-2025-04-14",
    method={"type": "supervised"},
)
print(f"  → job_id : {job.id}")
print(f"  → status : {job.status}")

# ── 3. Poll until completion ──────────────────────────────────────────────────

print("\nWaiting for job to complete (this may take several minutes) ...")
while True:
    job = client.fine_tuning.jobs.retrieve(job.id)
    print(f"  status: {job.status}")

    if job.status in ("succeeded", "failed", "cancelled"):
        break

    time.sleep(30)

# ── 4. Result ─────────────────────────────────────────────────────────────────

if job.status == "succeeded":
    print(f"\nFine-tuning complete!")
    print(f"Fine-tuned model ID: {job.fine_tuned_model}")
    # Save model ID for use in predict.py
    with open("data/model_id.txt", "w") as f:
        f.write(job.fine_tuned_model)
    print("Model ID saved to data/model_id.txt")
else:
    print(f"\nJob ended with status: {job.status}")
