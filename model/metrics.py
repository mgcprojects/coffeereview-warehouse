# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - the metrics that every arm is scored with
#
# How I score a prediction file:
# - Every model saves its predictions in the exact same format, with the columns url, split, predicted_rating and predicted_band.
# - The file is joined to the raw ratings by url, so every model is scored against the same true ratings.
# - The mean absolute error (MAE) is in points. Macro-F1 is the plain average of the F1 of each band, so the small low band counts as much as the big high band.
# - The band accuracy is the share of reviews placed in the right one of the three bands.
#
# Run it from the repo folder with python -m model.metrics results/model/predictions_nb.csv


# 1. IMPORT LIBRARIES

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from model.common import BANDS, load_split_reviews

PRED_COLUMNS = ["url", "split", "predicted_rating", "predicted_band"] # The one format that every prediction file has


# 2. THE THREE NUMBERS

# The mean absolute error in rating points
def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


# The F1 of each band, and then the plain average of the three
def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, labels=list(BANDS), average="macro", zero_division=0))


# The share of reviews placed in the right band
def band_accuracy(y_true, y_pred):
    return float(accuracy_score(y_true, y_pred))


# 3. SCORE A PREDICTION FILE

# Check that a prediction table has the right columns and one row per url
def check_predictions(pred):
    missing = [c for c in PRED_COLUMNS if c not in pred.columns]
    if missing:
        raise ValueError(f"prediction file is missing columns {missing}")
    if pred["url"].duplicated().any():
        raise ValueError("prediction file has a url more than once")
    bad = set(pred["predicted_band"]) - set(BANDS)
    if bad:
        raise ValueError(f"unknown bands {bad}")


# Join the predictions to the true ratings and score one split
def score_predictions(pred, split="test", truth=None):
    check_predictions(pred)
    truth = load_split_reviews() if truth is None else truth
    df = truth[truth["split"] == split].merge(pred.drop(columns="split"), on="url", how="inner")
    if df.empty:
        raise ValueError(f"no predictions for the {split} split")
    return {
        "split": split,
        "n": len(df),
        "n_in_split": int((truth["split"] == split).sum()),
        "mae": mae(df["rating"], df["predicted_rating"]),
        "macro_f1": macro_f1(df["band"], df["predicted_band"]),
        "accuracy": band_accuracy(df["band"], df["predicted_band"]),
    }


def main(paths):
    for path in paths:
        for split in ("validation", "test"):
            try:
                print(path, score_predictions(pd.read_csv(path), split))
            except ValueError as err:
                print(path, split, err)


if __name__ == "__main__":
    main(sys.argv[1:])
