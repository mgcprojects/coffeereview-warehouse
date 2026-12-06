# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - load the predictions and run the divergence queries
#
# How I run the divergence analysis:
# - Each model saved its predictions to results/model/predictions_<arm>.csv, with the columns url, split, predicted_rating and predicted_band.
# - All of those files get loaded into analysis.prediction except for the two baselines (mean and majority), which predict the same number for every review without reading its text.
# - The four arms are Naive Bayes and the language model with zero-shot, few-shot and the QLoRA fine-tune. A new prediction file is picked up without changing the code.
# - The split comes from data/splits/split_v1.csv, which is the one every model uses.


# 1. IMPORT LIBRARIES AND SETTINGS

import os # os to read MODEL_RESULTS and SPLIT_FILE
import sys # sys to find the analysis folder's own modules
from pathlib import Path # Path to build the file locations

import matplotlib
matplotlib.use("Agg") # Draws the figures straight to files
import matplotlib.pyplot as plt # matplotlib for the figure
import pandas as pd # pandas to read the prediction files

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_common import REPO, RESULTS, SQL_DIR, COLORS, GREY, INK, FIGURE_SIZE, connect, run_sql_file, save_table, style_axes, save_figure

MODEL_RESULTS = Path(os.environ.get("MODEL_RESULTS", REPO / "results" / "model"))
SPLIT_FILE = Path(os.environ.get("SPLIT_FILE", REPO / "data" / "splits" / "split_v1.csv"))
OUT = RESULTS / "divergence"
BASELINES = {"mean", "majority"} # There's no text behind these, so there's no divergence to read
EXPECTED_ARMS = {"nb": "Naive Bayes", "zero_shot": "base model, zero-shot", "few_shot": "base model, few-shot", "lora": "QLoRA fine-tune"}


# 2. FIND AND LOAD THE PREDICTION FILES
# The name of an arm is the part of the file name after predictions_. If a file is missing a column, or its urls don't match the warehouse, the run stops instead of loading half a table.

def find_arms():
    arms = {}
    for path in sorted(MODEL_RESULTS.glob("predictions_*.csv")):
        arm = path.stem.removeprefix("predictions_")
        if arm not in BASELINES:
            arms[arm] = path
    return arms

def load(arms):
    split = pd.read_csv(SPLIT_FILE) if SPLIT_FILE.exists() else None
    frames = []
    for arm, path in arms.items():
        df = pd.read_csv(path)
        missing = {"url", "predicted_rating"} - set(df.columns)
        if missing:
            raise ValueError(f"{path} is missing {missing}")
        if "split" not in df.columns:
            if split is None:
                raise ValueError(f"{path} has no split column and {SPLIT_FILE} isn't there")
            df = df.merge(split, on="url", how="left")
        df["arm"] = arm
        df["predicted_band"] = df.get("predicted_band")
        frames.append(df[["url", "arm", "split", "predicted_rating", "predicted_band"]].dropna(subset=["predicted_rating"]))
    rows = pd.concat(frames) if frames else pd.DataFrame(columns=["url", "arm", "split", "predicted_rating", "predicted_band"])
    with connect() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE analysis.split, analysis.prediction")
        if split is not None:
            with cur.copy("COPY analysis.split (url, split) FROM STDIN") as copy:
                for row in split[["url", "split"]].itertuples(index=False):
                    copy.write_row(tuple(row))
        with cur.copy("COPY analysis.prediction (url, arm, split, predicted_rating, predicted_band) FROM STDIN") as copy:
            for row in rows.itertuples(index=False):
                copy.write_row((row.url, row.arm, row.split, float(row.predicted_rating),
                                None if pd.isna(row.predicted_band) else str(row.predicted_band)))
        cur.execute("SELECT COUNT(*) FROM analysis.prediction p LEFT JOIN analysis.v_review v ON v.url = p.url WHERE v.url IS NULL")
        unmatched = cur.fetchone()[0]
    if unmatched:
        raise ValueError(f"{unmatched} predictions have a url that isn't in the warehouse")
    return rows


# 3. WHICH ARMS ARE LOADED

arms = find_arms()
rows = load(arms)
status = pd.DataFrame([{
    "arm": key,
    "what it is": label,
    "status": f"loaded, {int((rows['arm'] == key).sum()):,} predictions, {int(((rows['arm'] == key) & (rows['split'] == 'test')).sum()):,} on test" if key in arms
              else "no prediction file",
} for key, label in EXPECTED_ARMS.items()] + [{"arm": a, "what it is": "other prediction file", "status": "loaded"} for a in arms if a not in EXPECTED_ARMS])
save_table(status, OUT, "00_arms", "Prediction arms in this run",
           f"Read from {MODEL_RESULTS.relative_to(REPO) if MODEL_RESULTS.is_relative_to(REPO) else MODEL_RESULTS}.")
print(status.to_string(index=False))


# 4. RUN THE QUERIES

results = run_sql_file(SQL_DIR / "FP_DM_3_3_divergence.sql", OUT)
print(f"Ran {len(results)} divergence queries, saved to {OUT}")


# 5. FIGURE OF THE EXCESS DIVERGENCE BY ORIGIN COUNTRY
# There's one panel per arm, two in each row, with the countries that have 15 or more test reviews. A bar to the right means that the text reads warmer than the grade, once the pull toward the average is taken out.

by_country = results.get(4, pd.DataFrame())
if not by_country.empty:
    panel_arms = list(dict.fromkeys(by_country["arm"]))
    grid_rows = -(-len(panel_arms) // 2) # Two panels in each row
    fig, axes = plt.subplots(grid_rows, 2, figsize=(FIGURE_SIZE[0] * 2, FIGURE_SIZE[1] * grid_rows), squeeze=False)
    for ax, arm in zip(axes.flat, panel_arms):
        d = by_country[by_country["arm"] == arm].astype({"excess_divergence": float}).sort_values(["excess_divergence", "country"])
        ax.barh([f"{c} ({n})" for c, n in zip(d["country"], d["test_reviews"])], d["excess_divergence"],
                color=[COLORS[0] if v >= 0 else COLORS[1] for v in d["excess_divergence"]], height=0.7)
        ax.axvline(0, color=GREY, linewidth=1)
        ax.set_xlabel("excess divergence (points, test split)")
        ax.set_title(EXPECTED_ARMS.get(arm, arm), fontsize=16)
        style_axes(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color="#e6e5e1", linewidth=0.8)
    fig.suptitle("Text reads warmer (right) or cooler (left)\nthan the published grade", color=INK, fontsize=16)
    save_figure(fig, "divergence_by_origin_country.png")
    print("Saved the divergence figure")
