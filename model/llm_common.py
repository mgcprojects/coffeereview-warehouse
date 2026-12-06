# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - what the three language-model arms share
#
# How I set up the language models:
# - All three approaches use the same prompt. The system message says what the number is and asks for that number only, and the user message is the blind assessment.
# - The zero-shot setup sends only that. The few-shot setup puts six scored training reviews in front of it, two from each band, as earlier turns of the chat. The QLoRA fine-tune is trained on the zero-shot prompt with the true rating as the answer.
# - The model answers with greedy decoding, so running it again gives the same text.
# - The rating is the first number from 50 to 100 in the reply that isn't the "/100" or "out of 100" part. A reply that can't be read gets the training mean instead, and it's counted.
# - The rating gives the band through the same band_of() that Naive Bayes uses, so all four arms are scored the same way.
# - On a CUDA graphics card the model loads in 4 bits (NF4) and computes in fp16, because the RTX 2060 doesn't have bf16. Without CUDA it loads in fp32 on the CPU, which is only meant for a quick test.


# 1. IMPORT LIBRARIES

import json
import re
import time

import numpy as np
import pandas as pd

from model.common import BANDS, RESULTS_DIR, SEED, band_of

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct" # The base model of all three language-model arms
MAX_NEW_TOKENS = 8 # A rating is two or three digits, with a few spare in case it adds "points"
N_SHOTS_PER_BAND = 2 # This makes the six examples of the few-shot prompt

SYSTEM_PROMPT = (
    "You are an expert coffee cupper. You will read the blind assessment from a published coffee review. "
    "Reply with the overall rating the coffee received on a 100-point scale, as a single whole number and nothing else."
)
USER_TEMPLATE = "Blind assessment: {text}\n\nOverall rating:"


# 2. PROMPTS

# Build the chat messages for one review, with the scored examples in front if there are any
def build_messages(text, shots=()):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot_text, shot_rating in shots:
        messages.append({"role": "user", "content": USER_TEMPLATE.format(text=shot_text)})
        messages.append({"role": "assistant", "content": str(int(shot_rating))})
    messages.append({"role": "user", "content": USER_TEMPLATE.format(text=text)})
    return messages


# Pick the few-shot examples from the training split only, two from each band, fixed by the seed
def pick_shots(train, per_band=N_SHOTS_PER_BAND, seed=SEED):
    rng = np.random.default_rng(seed)
    picks = []
    for band in BANDS:
        rows = train[train["band"] == band]
        idx = rng.choice(len(rows), size=min(per_band, len(rows)), replace=False)
        picks += [(rows.iloc[i]["text"], int(rows.iloc[i]["rating"])) for i in idx]
    order = rng.permutation(len(picks)) # Mixed so that the bands don't come in order of score
    return [picks[i] for i in order]


# 3. READ THE NUMBER BACK

NUMBER = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)(?![\d])")


# Find the first number in the model's reply that can be a rating, or None when there isn't one
def parse_rating(reply, low=50, high=100):
    if reply is None:
        return None
    text = str(reply)
    for m in NUMBER.finditer(text):
        before = text[:m.start()].rstrip().lower()
        if before.endswith("/") or before.endswith("out of"): # Skips the 100 in "92/100" or "out of 100"
            continue
        value = float(m.group(1))
        if low <= value <= high:
            return value
    return None


# 4. LOAD THE MODEL

# Load the tokenizer and the model, in 4 bits on a CUDA card, with a LoRA adapter on top if one is given
def load_model(model_name=BASE_MODEL, adapter=None, four_bit=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cuda = torch.cuda.is_available()
    four_bit = cuda if four_bit is None else four_bit
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left" # Generating in batches needs the padding on the left
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16, # Computes in fp16, since the RTX 2060 doesn't have bf16
        )
        kwargs["device_map"] = {"": 0}
    kwargs["dtype"] = torch.float16 if cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if not four_bit and cuda:
        model = model.to("cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


# 5. GENERATE

# Get the greedy replies for a list of prompts, one batch at a time
def generate(tok, model, message_lists, batch_size=8, max_new_tokens=MAX_NEW_TOKENS):
    import torch

    replies = []
    device = next(model.parameters()).device
    for start in range(0, len(message_lists), batch_size):
        batch = message_lists[start:start + batch_size]
        prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        new = out[:, enc["input_ids"].shape[1]:] # Only the tokens that come after the prompt
        replies += tok.batch_decode(new, skip_special_tokens=True)
    return replies


# 6. TURN REPLIES INTO THE PREDICTION FILE

# Build the four-column prediction table that every arm shares, where the replies that can't be read get the fallback rating
def to_predictions(rows, replies, fallback):
    parsed = [parse_rating(r) for r in replies]
    rating = [fallback if p is None else p for p in parsed]
    pred = pd.DataFrame({
        "url": rows["url"].to_numpy(), "split": rows["split"].to_numpy(),
        "predicted_rating": rating, "predicted_band": band_of(rating),
    })
    raw = pd.DataFrame({"url": rows["url"].to_numpy(), "reply": replies, "parsed": parsed})
    return pred, raw, int(sum(p is None for p in parsed))


# Save the predictions, the raw replies and a small log of the run next to each other
def save_run(arm, pred, raw, info, out_dir=RESULTS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out_dir / f"predictions_{arm}.csv", index=False)
    raw.to_csv(out_dir / f"raw_replies_{arm}.csv", index=False)
    info = {**info, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / f"run_{arm}.json").write_text(json.dumps(info, indent=2))
    return out_dir / f"predictions_{arm}.csv"
