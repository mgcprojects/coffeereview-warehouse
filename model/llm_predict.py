# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - run the zero-shot setup, the few-shot setup or the QLoRA fine-tune
#
# How I run a language model:
# - I read the same split file as Naive Bayes and predict the splits I ask for, which is the test split by default.
# - The few-shot examples come from the training split only, so nothing from validation or test ever gets into a prompt.
# - The predictions are saved to results/model/predictions_<arm>.csv in the same format as every other arm, along with the raw replies and a log with the time, the peak graphics memory and how many replies couldn't be read.
# - The file is then graded by the same evaluation script as every other arm.
# - The replies are saved to partial_<arm>.csv every 128 rows, so with --resume a run that was cut off keeps those and only does the rest.
#
# Run it from the repo folder, for example:
#   python -m model.llm_predict --arm zero_shot
#   python -m model.llm_predict --arm few_shot
#   python -m model.llm_predict --arm lora --adapter results/model/lora_adapter


# 1. IMPORT LIBRARIES

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from model.common import RESULTS_DIR, load_split_reviews
from model.llm_common import BASE_MODEL, build_messages, generate, load_model, pick_shots, save_run, to_predictions
from model.metrics import score_predictions

ARMS = ("zero_shot", "few_shot", "lora")
CHUNK = 128 # Rows between each save of the partial file


# 2. RUN ONE ARM

def run_arm(arm, model_name=BASE_MODEL, adapter=None, splits=("test",), limit=None,
            batch_size=8, four_bit=None, out_dir=RESULTS_DIR, data=None, resume=False, chunk=CHUNK):
    import torch

    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if arm == "lora" and not adapter:
        raise ValueError("the lora arm needs --adapter")
    out_dir = Path(out_dir)
    df = load_split_reviews() if data is None else data
    train = df[df["split"] == "train"]
    rows = df[df["split"].isin(splits)]
    if limit:
        rows = rows.head(limit)
    shots = pick_shots(train) if arm == "few_shot" else ()
    fallback = float(train["rating"].mean()) # What a reply that can't be read becomes

    # The replies that an earlier run already saved before it was cut off
    part_csv, part_json = out_dir / f"partial_{arm}.csv", out_dir / f"partial_{arm}.json"
    done, before = {}, {"seconds": 0.0, "peak_vram_gb": 0.0}
    if resume and part_csv.exists():
        old = pd.read_csv(part_csv, dtype=str, keep_default_na=False)
        done = dict(zip(old["url"], old["reply"]))
        if part_json.exists():
            before = json.loads(part_json.read_text())
        print(f"resuming {arm}: {sum(u in done for u in rows['url'])} of {len(rows)} rows already done", flush=True)
    else:
        part_csv.unlink(missing_ok=True)
        part_json.unlink(missing_ok=True)
    todo = rows[~rows["url"].isin(done)]

    start = time.time()
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    def elapsed():
        peak = max(before["peak_vram_gb"], round(torch.cuda.max_memory_allocated() / 1e9, 2)) if cuda else None
        return round(before["seconds"] + time.time() - start, 1), peak

    if len(todo):
        out_dir.mkdir(parents=True, exist_ok=True)
        tok, model = load_model(model_name, adapter=adapter if arm == "lora" else None, four_bit=four_bit)
        for c in range(0, len(todo), chunk): # Each chunk is added to the partial file, so a run that's cut off loses one chunk at most
            part = todo.iloc[c:c + chunk]
            replies = generate(tok, model, [build_messages(t, shots) for t in part["text"]], batch_size=batch_size)
            pd.DataFrame({"url": part["url"].to_numpy(), "reply": replies}).to_csv(
                part_csv, mode="a", header=not part_csv.exists(), index=False)
            done.update(zip(part["url"], replies))
            seconds, peak = elapsed()
            part_json.write_text(json.dumps({"seconds": seconds, "peak_vram_gb": peak or 0.0}))
            print(f"{arm}: {len(rows) - len(todo) + c + len(part)}/{len(rows)} rows, {seconds:.0f}s", flush=True)

    replies = [done[u] for u in rows["url"]]
    pred, raw, n_fail = to_predictions(rows, replies, fallback)
    seconds, peak = elapsed()
    info = {
        "arm": arm, "model": model_name, "adapter": adapter, "splits": list(splits), "rows": len(rows),
        "parse_failures": n_fail, "fallback_rating": fallback, "n_shots": len(shots),
        "seconds": seconds, "resumed": bool(resume and len(todo) < len(rows)),
        "peak_vram_gb": peak,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
    }
    path = save_run(arm, pred, raw, info, out_dir)
    part_csv.unlink(missing_ok=True) # The finished files replace the partial ones
    part_json.unlink(missing_ok=True)
    return path, pred, info


# 3. COMMAND LINE

def main():
    ap = argparse.ArgumentParser(description="Run one LLM arm")
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--model", default=BASE_MODEL, help="Hugging Face name or a local folder")
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder, for --arm lora")
    ap.add_argument("--splits", nargs="+", default=["test"], help="test, validation, train, or several")
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows, for a quick check")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--no-4bit", action="store_true", help="load in fp16 instead of 4 bits")
    ap.add_argument("--out-dir", default=str(RESULTS_DIR))
    ap.add_argument("--resume", action="store_true", help="keep the replies in partial_<arm>.csv from a run that was cut off")
    args = ap.parse_args()

    path, pred, info = run_arm(args.arm, args.model, args.adapter, tuple(args.splits), args.limit,
                               args.batch_size, False if args.no_4bit else None, args.out_dir, resume=args.resume)
    print(info)
    for split in args.splits:
        if split != "train":
            print(score_predictions(pred, split))


if __name__ == "__main__":
    main()
