# Running the Language Models on the GPU

Mauricio Gonzalez

CS 7050 Data Warehouse and Mining, Section W01, Fall 2026

Instructor: Ferosh Jacob

The three language-model arms take four runs, starting with zero-shot and few-shot, followed by the QLoRA fine-tune and then the predictions of the fine-tuned model. Each arm saves its predictions to results/model/predictions_\<arm\>.csv, and notebook 2 scores all of them with the same code as Naive Bayes.

I ran them on 2026-11-15 on a laptop's RTX 2060 with 6 GB of graphics memory. The run succeeded on one attempt and took 51 minutes with the model download included. The times and memory in section 3 were measured from its run logs (results/model/run_*.json).

## 1. Setting Up the Laptop

This only has to be done once, from the repo folder, in a fresh virtual environment with Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r model/requirements-gpu.txt
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
python -c "import bitsandbytes, peft, transformers; print('ok')"
```

The torch line installs the CUDA 12.6 build, which works on the RTX 2060. The 4-bit loading works on Windows too, because bitsandbytes has a Windows wheel on PyPI.

Since the laptop's own Python is 3.10 and transformers 5 needs 3.11 or newer, I built .venv with Python 3.12 using uv.

```bash
uv venv --python 3.12 .venv
```

Rather than the ranges in model/requirements-gpu.txt, I installed the exact versions transformers 5.22.1, peft 0.21.2, accelerate 1.15.0, bitsandbytes 0.50.2, safetensors 0.8.0, tokenizers 0.23.3 and huggingface_hub 2.4.0. If the torch check at the end of the setup commands shows a CUDA 13 build rather than 2.14.0+cu126, it means a later install pulled torch from PyPI, and running the torch line again fixes it.

The first run downloads Qwen2.5-1.5B-Instruct from Hugging Face, which is about 3 GB. It isn't a gated model, so it doesn't need a login.

## 2. Running the Models

Before the real runs, I check that everything works on 16 rows, which should finish in a minute or two and print a line of metrics.

```bash
python -m model.llm_predict --arm zero_shot --limit 16 --out-dir /tmp/check
```

These are the real runs.

```bash
# Zero-shot on the test split
python -m model.llm_predict --arm zero_shot --batch-size 16

# Few-shot on the test split, with a smaller batch because its prompt is about seven times longer
python -m model.llm_predict --arm few_shot --batch-size 4

# The QLoRA fine-tune on the training split, checking the validation loss every 100 updates and keeping the best adapter
python -m model.lora_train

# The predictions of the fine-tuned model on the test split
python -m model.llm_predict --arm lora --adapter results/model/lora_adapter --batch-size 16
```

If a run stops partway through, because of a crash or the laptop going to sleep, running the same line with --resume continues it. The training picks up from its last checkpoint, which is saved every 50 updates and at the end of each epoch. A prediction run keeps the replies it already saved to partial_\<arm\>.csv, every 128 rows, and only does the rest.

If the training runs out of memory, the fix is to halve the batch and double the accumulation as below, which keeps 16 reviews per update. If it still doesn't fit, adding --max-len 256 helps.

```bash
python -m model.lora_train --batch-size 2 --grad-accum 8
```

To save computing time, I only ran the models on the test split. Adding --splits train validation test to the llm_predict lines predicts every review instead, which takes about six and a half times as long. The fine-tune's predictions on the training split are in-sample, so they shouldn't be scored.

## 3. Time and Graphics Memory

| Run | Rows | Time on the RTX 2060 | Peak graphics memory |
|---|---|---|---|
| Model download | | about 3.5 min, once | |
| Zero-shot | 1,056 test | 46 s | 1.54 GB |
| Few-shot | 1,056 test | 2.6 min | 1.42 GB |
| QLoRA training, 2 epochs | 4,925 training, 1,055 validation | 42.3 min | 5.13 GB |
| QLoRA predictions | 1,056 test | 71 s | 1.86 GB |

*Table 1. The time and peak graphics memory of each run.*

These numbers are the seconds and peak_vram_gb of results/model/run_zero_shot.json, run_few_shot.json, run_lora_adapter_train.json and run_lora.json, and the GPU time adds up to about 47 minutes. The prediction runs are short, since a reply is at most 8 new tokens.

The training took 4.1 seconds per update over 616 updates, with the validation checks included. Its peak was 5.13 GB, so a batch of 4 is the right size for a 6 GB card.

## 4. After the Runs

- The weights of the adapter aren't in this repository, because results/model/lora_adapter/ is about 70 MB in fp32 and is in .gitignore. The training log, run_lora_adapter_train.json, is what I kept.
- Notebook 2 loads the winning arm into the warehouse. The QLoRA fine-tune goes in on test if it beats Naive Bayes on accuracy, and otherwise Naive Bayes goes in on every row. The fact table holds one arm at a time. It can also be done by hand with the command below.

```bash
python -m model.load_predictions results/model/predictions_lora.csv --splits test
```
