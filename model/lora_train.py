# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - the QLoRA fine-tune
#
# How I fine-tune the model:
# - The base model is loaded in 4 bits (NF4, double quantization) and computes in fp16, and I only train a LoRA adapter on its attention and MLP layers.
# - Each example is the zero-shot prompt followed by the true rating. The loss only looks at the rating, so the model isn't trained to repeat the review.
# - It's trained on the 70% training split. The validation loss is checked every 100 updates and at the end of each epoch, and I kept the adapter with the lowest one.
# - In order to fit in the 6 GB of the RTX 2060, which doesn't have bf16, it uses fp16 with a gradient scaler, gradient checkpointing, and a batch of 4 with 4 accumulation steps.
# - A checkpoint is saved every 50 updates and at the end of each epoch, so a run that's cut off picks up where it was with --resume. It's written under a temporary name and then swapped in, so being cut off in the middle of a save can't break it.
# - When it resumes, it skips the batches of the epoch it already did and adds the time from the earlier runs to the log. The dropout draws aren't restored, so a resumed run isn't bit-identical to one that never stopped.
# - Without CUDA it trains in fp32 on the CPU with no 4-bit loading, which is only meant for a quick test.
#
# Run it from the repo folder with python -m model.lora_train


# 1. IMPORT LIBRARIES

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from model.common import RESULTS_DIR, SEED, load_split_reviews
from model.llm_common import BASE_MODEL, build_messages

DEFAULTS = {
    "epochs": 2, # Two passes over the 4,925 training reviews
    "batch_size": 4, # Reviews per forward pass
    "grad_accum": 4, # Steps added up before each update, which makes 16 reviews per update
    "lr": 2e-4, # The usual LoRA learning rate
    "warmup": 0.03, # The share of the updates spent warming up the learning rate
    "max_len": 384, # The tokens per example, which fits the longest review
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "eval_every": 100, # Updates between validation checks
    "save_every": 50, # Updates between the checkpoints a run can resume from
}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"] # Every linear layer in a Qwen2 block


# 2. BUILD THE TRAINING EXAMPLES

# Get the tokens of the prompt and the rating, with the prompt left out of the loss
def encode(tok, text, rating, max_len):
    prompt = tok.apply_chat_template(build_messages(text), tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(str(int(rating)), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    p_ids = p_ids[-(max_len - len(a_ids)):] # Cut from the front if it's ever too long, so that the rating always stays
    return {"input_ids": p_ids + a_ids, "labels": [-100] * len(p_ids) + a_ids}


# Pad a list of examples into one batch
def collate(examples, pad_id):
    import torch

    width = max(len(e["input_ids"]) for e in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), width), -100, dtype=torch.long)
    mask = torch.zeros((len(examples), width), dtype=torch.long)
    for i, e in enumerate(examples):
        n = len(e["input_ids"])
        ids[i, :n] = torch.tensor(e["input_ids"])
        labels[i, :n] = torch.tensor(e["labels"])
        mask[i, :n] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


# 3. LOAD THE MODEL FOR TRAINING

def load_for_training(model_name, cfg, four_bit):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"dtype": torch.float16 if cuda else torch.float32}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        )
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if four_bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True) # The LoRA weights train in fp32, while the frozen base model stays in 4 bits
    elif cuda:
        model = model.to("cuda")
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    targets = [t for t in TARGETS if any(n.endswith(t) for n, _ in model.named_modules())]
    lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                      target_modules=targets, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    if cuda and not four_bit:
        for p in model.parameters(): # The scaler needs fp32 weights to unscale, so the LoRA weights being trained are kept in fp32
            if p.requires_grad:
                p.data = p.data.float()
    return tok, model


# 4. VALIDATION LOSS

def val_loss(model, batches):
    import torch

    model.eval()
    total, count = 0.0, 0
    device = next(model.parameters()).device
    with torch.no_grad():
        for b in batches:
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = model(**b).loss
            n = int((b["labels"] != -100).sum())
            total += float(loss) * n
            count += n
    model.train()
    return total / max(count, 1)


# 5. CHECKPOINTS TO RESUME FROM

# Write a folder under a temporary name and then swap it in, so that being cut off in the middle leaves the old one whole
def atomic_save(target, write):
    import shutil

    target = Path(target)
    tmp, old = target.with_name(target.name + ".tmp"), target.with_name(target.name + ".old")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    write(tmp)
    if target.exists():
        shutil.rmtree(old, ignore_errors=True)
        target.rename(old)
    tmp.rename(target)
    shutil.rmtree(old, ignore_errors=True)


# Find the checkpoint to resume from, or the previous one if the run was cut off between the two renames
def latest_checkpoint(ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    for d in (ckpt_dir, ckpt_dir.with_name(ckpt_dir.name + ".old")):
        if (d / "state.json").exists():
            return d
    return None


# 6. TRAIN

def train(model_name=BASE_MODEL, out_dir=RESULTS_DIR / "lora_adapter", cfg=None, four_bit=None,
          limit_train=None, limit_val=None, max_steps=None, resume=False, data=None):
    import torch
    from transformers import get_linear_schedule_with_warmup

    cfg = {**DEFAULTS, **(cfg or {})}
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    cuda = torch.cuda.is_available()
    four_bit = cuda if four_bit is None else four_bit
    out_dir = Path(out_dir)
    ckpt_dir = out_dir.parent / (out_dir.name + "_checkpoint")

    df = load_split_reviews() if data is None else data
    tr = df[df["split"] == "train"].sample(frac=1.0, random_state=SEED) # Shuffled once with the seed
    va = df[df["split"] == "validation"]
    if limit_train:
        tr = tr.head(limit_train)
    if limit_val:
        va = va.head(limit_val)

    tok, model = load_for_training(model_name, cfg, four_bit)
    device = next(model.parameters()).device
    train_ex = [encode(tok, t, r, cfg["max_len"]) for t, r in zip(tr["text"], tr["rating"])]
    val_ex = [encode(tok, t, r, cfg["max_len"]) for t, r in zip(va["text"], va["rating"])]
    val_batches = [collate(val_ex[i:i + cfg["batch_size"]], tok.pad_token_id) for i in range(0, len(val_ex), cfg["batch_size"])]

    micro_per_epoch = math.ceil(len(train_ex) / cfg["batch_size"])
    updates = math.ceil(micro_per_epoch / cfg["grad_accum"]) * cfg["epochs"]
    if max_steps:
        updates = min(updates, max_steps)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup"] * updates), updates)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    state = {"epoch": 0, "step": 0, "micro": 0, "best_val": float("inf"), "history": [], "seconds": 0.0, "peak_vram_gb": 0.0}
    found = latest_checkpoint(ckpt_dir) if resume else None
    if found:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        state = {**state, **json.loads((found / "state.json").read_text())}
        set_peft_model_state_dict(model, load_file(str(found / "adapter_model.safetensors")))
        opt.load_state_dict(torch.load(found / "optimizer.pt", map_location=device))
        sched.load_state_dict(torch.load(found / "scheduler.pt"))
        if (found / "scaler.pt").exists():
            scaler.load_state_dict(torch.load(found / "scaler.pt"))
        print(f"resumed at epoch {state['epoch']}, update {state['step']}, batch {state['micro']} of the epoch", flush=True)

    start = time.time()
    seconds_before = state["seconds"] # The time spent in earlier runs, so that a resumed run reports the whole time

    def note_time():
        state["seconds"] = round(seconds_before + time.time() - start, 1)
        if cuda:
            state["peak_vram_gb"] = max(state["peak_vram_gb"], round(torch.cuda.max_memory_allocated() / 1e9, 2))

    def check(tag):
        loss = val_loss(model, val_batches)
        state["history"].append({"step": state["step"], "epoch": state["epoch"], "tag": tag, "val_loss": loss})
        print(f"step {state['step']} epoch {state['epoch']} {tag} val_loss {loss:.4f}", flush=True)
        if loss < state["best_val"]:
            state["best_val"] = loss
            atomic_save(out_dir, lambda d: (model.save_pretrained(d), tok.save_pretrained(d))) # Only the adapter is saved, which is a few tens of MB

    def save_checkpoint():
        note_time()
        def write(d):
            model.save_pretrained(d)
            torch.save(opt.state_dict(), d / "optimizer.pt")
            torch.save(sched.state_dict(), d / "scheduler.pt")
            torch.save(scaler.state_dict(), d / "scaler.pt")
            (d / "state.json").write_text(json.dumps(state))
        atomic_save(ckpt_dir, write)

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model.train()
    done = state["step"] >= updates
    while state["epoch"] < cfg["epochs"] and not done:
        rng = np.random.default_rng(SEED + state["epoch"]) # A new order every epoch, but the same one on every run
        order = rng.permutation(len(train_ex))
        skip = state["micro"] # The batches of this epoch that were already done before the run was cut off
        micro = 0
        for i in range(0, len(order), cfg["batch_size"]):
            if micro < skip:
                micro += 1
                continue
            batch = collate([train_ex[j] for j in order[i:i + cfg["batch_size"]]], tok.pad_token_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cuda):
                loss = model(**batch).loss / cfg["grad_accum"]
            scaler.scale(loss).backward()
            micro += 1
            if micro % cfg["grad_accum"] == 0 or i + cfg["batch_size"] >= len(order):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                state["step"] += 1
                state["micro"] = micro
                if state["step"] % 10 == 0:
                    print(f"step {state['step']}/{updates} train_loss {float(loss) * cfg['grad_accum']:.4f} {time.time() - start:.0f}s", flush=True)
                if state["step"] % cfg["eval_every"] == 0:
                    check("mid-epoch")
                if state["step"] >= updates:
                    done = True
                    break
                if state["step"] % cfg["save_every"] == 0:
                    save_checkpoint() # The point to resume from in the middle of an epoch
        state["epoch"] += 1
        state["micro"] = 0
        check("end of epoch")
        save_checkpoint() # The point to resume from at the end of an epoch

    note_time()
    info = {
        "model": model_name, "config": cfg, "four_bit": four_bit, "train_rows": len(train_ex), "val_rows": len(val_ex),
        "updates": state["step"], "best_val_loss": state["best_val"], "history": state["history"],
        "seconds": state["seconds"], "resumed": bool(found),
        "peak_vram_gb": state["peak_vram_gb"] if cuda else None,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "trainable_params": sum(p.numel() for p in params),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir.parent / f"run_{out_dir.name}_train.json").write_text(json.dumps(info, indent=2))
    return out_dir, info


# 7. COMMAND LINE

def main():
    ap = argparse.ArgumentParser(description="QLoRA fine-tune of the rating model")
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--out", default=str(RESULTS_DIR / "lora_adapter"))
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    ap.add_argument("--grad-accum", type=int, default=DEFAULTS["grad_accum"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--max-len", type=int, default=DEFAULTS["max_len"])
    ap.add_argument("--eval-every", type=int, default=DEFAULTS["eval_every"])
    ap.add_argument("--save-every", type=int, default=DEFAULTS["save_every"], help="updates between resume checkpoints")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N updates, for a quick check")
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--resume", action="store_true", help="carry on from the last checkpoint")
    args = ap.parse_args()
    cfg = {"epochs": args.epochs, "batch_size": args.batch_size, "grad_accum": args.grad_accum, "lr": args.lr,
           "max_len": args.max_len, "eval_every": args.eval_every, "save_every": args.save_every}
    out, info = train(args.model, args.out, cfg, False if args.no_4bit else None,
                      args.limit_train, args.limit_val, args.max_steps, args.resume)
    print(json.dumps({k: v for k, v in info.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
