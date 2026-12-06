# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - the training, validation and test split
#
# How I made the split:
# - Only the reviews with a blind_assessment and a numeric rating go in, and the rest are counted and left out of the file.
# - I split the data 70/15/15 into training, validation and test by score band, so each one keeps the same mix of the three bands.
# - This takes two cuts with a fixed random seed of 42, the first one taking 70% for training and the second one splitting the other 30% in half.
# - The file only has two columns, url and split, and every model reads this same file.
#
# Run it from the repo folder with python -m model.make_split


# 1. IMPORT LIBRARIES

import json

import pandas as pd
from sklearn.model_selection import train_test_split

from model.common import SEED, SPLIT_CSV, load_reviews


# 2. CUT THE SPLIT

# Split the reviews 70/15/15 by band, returning the url and the split of each one
def make_split(df, seed=SEED):
    train, rest = train_test_split(df, train_size=0.70, stratify=df["band"], random_state=seed)
    val, test = train_test_split(rest, train_size=0.50, stratify=rest["band"], random_state=seed)
    parts = [train.assign(split="train"), val.assign(split="validation"), test.assign(split="test")]
    out = pd.concat(parts)[["url", "split"]]
    return out.sort_values("url").reset_index(drop=True) # Sorted so that the file is the same on every run


# 3. WRITE THE FILE

def main():
    df, dropped = load_reviews()
    split = make_split(df)
    SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(SPLIT_CSV, index=False)
    counts = df.merge(split, on="url").groupby(["split", "band"]).size().unstack()
    print(json.dumps(dropped))
    print(counts)
    print(split["split"].value_counts())


if __name__ == "__main__":
    main()
