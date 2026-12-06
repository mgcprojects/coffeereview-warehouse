# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - shared paths, score bands and the raw data reader
#
# How I set up what every model script shares:
# - I read the raw CSV file as text and never write back to it. A rating has to be a whole number to count, so the 4 reviews scored NR are left out here.
# - A review also needs a blind_assessment to be used, so the 1 review with an empty one is left out as well.
# - The three score bands are defined in one place, BAND_CUTS, so every model and every metric uses the same ones.
# - The url is the main identifier across every file, since it's unique on all 7,041 rows.


# 1. PATHS AND CONSTANTS

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent # The repo folder
RAW_CSV = ROOT / "data" / "raw" / "reviews_feb_2023.csv" # The Kaggle file, which is only read
SPLIT_CSV = ROOT / "data" / "splits" / "split_v1.csv" # The one split that every model uses
RESULTS_DIR = ROOT / "results" / "model" # Where the prediction files are saved

SEED = 42 # Fixed for every random step
TEXT_COLUMN = "blind_assessment" # The text the models read

# Low is under 90, mid is 90 to 92, and high is 93 and up.
# I set them by equal depth, using the whole-point cutoffs that come closest to three equal parts while keeping a round 90.
BAND_CUTS = (90, 93) # A rating of 90 or more leaves the low band, and 93 or more is high
BANDS = ("low", "mid", "high") # In order of score


# 2. SCORE BANDS

# Turn ratings into score bands, which works on one number or a whole array
def band_of(rating):
    r = np.asarray(rating, dtype=float)
    out = np.where(r >= BAND_CUTS[1], "high", np.where(r >= BAND_CUTS[0], "mid", "low"))
    return out.item() if out.ndim == 0 else out


# 3. READ THE CSV FILE

# Read the raw reviews and keep the ones a model can use, along with how many were left out and why
def load_reviews(path=RAW_CSV):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False) # Everything comes in as text, and an empty cell stays as ""
    rating = pd.to_numeric(raw["rating"], errors="coerce")
    text = raw[TEXT_COLUMN].str.strip()
    no_text = text.eq("")
    no_rating = rating.isna()
    dropped = {
        "raw_rows": len(raw),
        "empty_blind_assessment": int(no_text.sum()),
        "non_numeric_rating": int((no_rating & ~no_text).sum()), # Counted after the reviews with no text, so that nothing is counted twice
    }
    keep = ~no_text & ~no_rating
    df = pd.DataFrame({
        "url": raw.loc[keep, "url"],
        "text": text[keep],
        "rating": rating[keep].astype(int),
    }).reset_index(drop=True)
    df["band"] = band_of(df["rating"])
    dropped["kept"] = len(df)
    return df, dropped


# Read the reviews along with the split each one belongs to
def load_split_reviews(split_path=SPLIT_CSV, raw_path=RAW_CSV):
    df, _ = load_reviews(raw_path)
    split = pd.read_csv(split_path)
    return df.merge(split, on="url", how="inner", validate="one_to_one")
