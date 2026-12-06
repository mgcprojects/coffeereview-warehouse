# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - the two baselines and Naive Bayes
#
# How I built Naive Bayes:
# - Each blind_assessment becomes a term vector, with one column per word or word pair, so every review becomes a row.
# - Naive Bayes picks the band with the largest prior times the product of the word likelihoods. I tried two versions, one that counts each word (multinomial) and one that only looks at whether the word is there (Bernoulli).
# - The word likelihoods use add-alpha smoothing, so that an unseen word doesn't cancel out an entire band.
# - Everything is trained on the training set only. The settings are picked by their macro-F1 on validation, and then test is scored once.
# - Naive Bayes predicts the band first and translates it into the median training score for that band, which is 87 for low, 91 for mid and 94 for high (it prints them when it runs). The median is the single number with the smallest average absolute error inside a band.
# - The two baselines are also fit on training, using the mean training rating for MAE and the most common training band for macro-F1.
#
# Run it from the repo folder with python -m model.naive_bayes


# 1. IMPORT LIBRARIES

import itertools
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import BernoulliNB, MultinomialNB

from model.common import BANDS, RESULTS_DIR, band_of, load_split_reviews
from model.metrics import band_accuracy, mae, macro_f1

GRID = {
    "kind": ["multinomial", "bernoulli"], # The count of each word, or only whether the word is there
    "ngram_max": [1, 2], # Single words, or single words plus word pairs
    "min_df": [1, 2, 5], # Leave out the words seen in fewer training reviews than this
    "alpha": [0.1, 0.5, 1.0], # The smoothing count added to every word
}


# 2. FROM A BAND TO A RATING

# The median training rating of each band, used to turn a band into a rating for the MAE
def band_points(train):
    return {b: float(train.loc[train["band"] == b, "rating"].median()) for b in BANDS}


# 3. BASELINES

# Guess the mean training rating for every review
def mean_baseline(train, rows):
    m = float(train["rating"].mean())
    return pd.DataFrame({"url": rows["url"], "split": rows["split"], "predicted_rating": m, "predicted_band": band_of(m)})


# Guess the most common training band for every review
def majority_baseline(train, rows, points):
    top = train["band"].value_counts().idxmax()
    return pd.DataFrame({"url": rows["url"], "split": rows["split"], "predicted_rating": points[top], "predicted_band": top})


# 4. NAIVE BAYES

# Build the vectorizer and the classifier for one group of settings
def build(kind, ngram_max, min_df, alpha):
    vec = CountVectorizer(lowercase=True, ngram_range=(1, ngram_max), min_df=min_df, binary=(kind == "bernoulli"))
    clf = MultinomialNB(alpha=alpha) if kind == "multinomial" else BernoulliNB(alpha=alpha)
    return vec, clf


# Train on the training text and return a function that predicts the bands of new text
def fit_nb(train, kind, ngram_max, min_df, alpha):
    vec, clf = build(kind, ngram_max, min_df, alpha)
    clf.fit(vec.fit_transform(train["text"]), train["band"]) # The priors come from how many training reviews each band has
    return lambda text: clf.predict(vec.transform(text)), vec, clf


# Try every group of settings, trained on the training set and scored on validation
def tune(train, val, points):
    rows = []
    for kind, ngram_max, min_df, alpha in itertools.product(*GRID.values()):
        predict, vec, _ = fit_nb(train, kind, ngram_max, min_df, alpha)
        band = predict(val["text"])
        rows.append({
            "kind": kind, "ngram_max": ngram_max, "min_df": min_df, "alpha": alpha,
            "vocabulary": len(vec.vocabulary_),
            "val_macro_f1": macro_f1(val["band"], band),
            "val_accuracy": band_accuracy(val["band"], band),
            "val_mae": mae(val["rating"], [points[b] for b in band]),
        })
    table = pd.DataFrame(rows)
    # The sort is stable, so two settings that tie on both scores keep the same order on every machine
    return table.sort_values(["val_macro_f1", "val_mae"], ascending=[False, True], kind="mergesort").reset_index(drop=True)


# Find the n terms with the biggest gap (or the smallest, if largest is False), with ties broken by the term itself
# The gaps are rounded to 9 places first, so that two terms with the same counts tie on every machine
def top_terms(feats, gap, n=15, largest=True):
    key = np.round(gap, 9)
    idx = np.lexsort((feats, -key if largest else key)) # lexsort sorts by the last key first
    return feats[idx[:n]].tolist()


# 5. RUN EVERYTHING AND SAVE

def main():
    df = load_split_reviews()
    train, val = df[df["split"] == "train"], df[df["split"] == "validation"]
    points = band_points(train)
    print("band points", points)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mean_baseline(train, df).to_csv(RESULTS_DIR / "predictions_mean.csv", index=False)
    majority_baseline(train, df, points).to_csv(RESULTS_DIR / "predictions_majority.csv", index=False)

    table = tune(train, val, points)
    table.to_csv(RESULTS_DIR / "nb_tuning.csv", index=False)
    best = table.iloc[0][list(GRID)].to_dict()
    best = {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()}
    print("best on validation", best)

    predict, vec, clf = fit_nb(train, **best) # Trained again with the chosen settings, and test is scored once below
    band = predict(df["text"])
    pred = pd.DataFrame({"url": df["url"], "split": df["split"], "predicted_rating": [points[b] for b in band], "predicted_band": band})
    pred.to_csv(RESULTS_DIR / "predictions_nb.csv", index=False)

    # The words with the biggest gap in log likelihood between the high and low bands
    feats = np.array(vec.get_feature_names_out())
    order = list(clf.classes_)
    gap = clf.feature_log_prob_[order.index("high")] - clf.feature_log_prob_[order.index("low")]
    words = {"high": top_terms(feats, gap, largest=True), "low": top_terms(feats, gap, largest=False)}
    run = {"best": best, "band_points": points, "vocabulary": len(vec.vocabulary_), "top_words": words}
    (RESULTS_DIR / "nb_run.json").write_text(json.dumps(run, indent=2))
    print(json.dumps(words))


if __name__ == "__main__":
    main()
