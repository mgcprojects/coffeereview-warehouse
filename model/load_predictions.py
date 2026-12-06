# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - load the predicted ratings back into the fact table
#
# How I load the predictions into the warehouse:
# - Any prediction file in the shared format works, which has the columns url, split, predicted_rating and predicted_band.
# - The predictions are joined to their original reviews in dw.fact_review by url. The warehouse has 7,037 reviews and the split has 7,036, because the review with an empty blind_assessment isn't in the split and stays NULL.
# - The fact table holds one arm at a time, so both columns are cleared first. This ensures that no review is left holding a different arm's number, and --keep-others turns it off.
# - The name of the arm comes from the file name (predictions_nb.csv is "nb"), unless --arm says otherwise.
# - Everything runs in one transaction, so if anything fails, nothing changes.
# - It prints how many rows of the file matched a review and how many didn't, so a problem with the urls shows up right away.
#
# Run it from the repo folder, for example:
#   python -m model.load_predictions results/model/predictions_nb.csv
#   python -m model.load_predictions results/model/predictions_lora.csv --splits test


# 1. IMPORT LIBRARIES

import argparse
import os
import re
from pathlib import Path

import pandas as pd
import psycopg
from psycopg import sql

from model.metrics import check_predictions

DEFAULT_DSN = os.environ.get("COFFEE_DW_DSN", "dbname=coffee_dw")


# 2. WORK OUT THE ARM AND READ THE FILE

# Turn predictions_few_shot.csv into few_shot
def arm_from_path(path):
    m = re.match(r"predictions_(.+)\.csv$", Path(path).name)
    if not m:
        raise ValueError(f"can't tell the arm from {path}, pass --arm")
    return m.group(1)


def read_predictions(path, splits=None):
    pred = pd.read_csv(path)
    check_predictions(pred)
    if splits:
        pred = pred[pred["split"].isin(splits)]
    return pred


# 3. LOAD INTO FACT_REVIEW

# Update predicted_rating and prediction_arm on the fact table, and return the counts
def load(conn, pred, arm, table="fact_review", schema="dw", keep_others=False):
    target = sql.Identifier(schema, table) if schema else sql.Identifier(table)
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute(sql.SQL("SELECT predicted_rating, prediction_arm, url FROM {} LIMIT 0").format(target)) # Fails here with a clear message if the columns aren't there yet
            cur.execute("CREATE TEMP TABLE tmp_predictions (url TEXT PRIMARY KEY, predicted_rating NUMERIC) ON COMMIT DROP")
            with cur.copy("COPY tmp_predictions (url, predicted_rating) FROM STDIN") as copy:
                for url, rating in zip(pred["url"], pred["predicted_rating"]):
                    copy.write_row((url, float(rating)))
            cleared = 0
            if not keep_others:
                cur.execute(sql.SQL("UPDATE {} SET predicted_rating = NULL, prediction_arm = NULL "
                                    "WHERE predicted_rating IS NOT NULL OR prediction_arm IS NOT NULL").format(target))
                cleared = cur.rowcount
            cur.execute(sql.SQL("UPDATE {} AS f SET predicted_rating = t.predicted_rating, prediction_arm = %s "
                                "FROM tmp_predictions AS t WHERE f.url = t.url").format(target), (arm,))
            updated = cur.rowcount
            cur.execute(sql.SQL("SELECT count(*) FROM tmp_predictions AS t WHERE NOT EXISTS "
                                "(SELECT 1 FROM {} AS f WHERE f.url = t.url)").format(target))
            unmatched = cur.fetchone()[0]
    return {"arm": arm, "file_rows": len(pred), "fact_rows_updated": updated,
            "file_rows_unmatched": unmatched, "fact_rows_cleared_first": cleared}


# 4. COMMAND LINE

def main():
    ap = argparse.ArgumentParser(description="Load a prediction file onto FACT_REVIEW")
    ap.add_argument("file")
    ap.add_argument("--arm", default=None, help="name stored in prediction_arm, default from the file name")
    ap.add_argument("--splits", nargs="+", default=None, help="only load these splits, default all in the file")
    ap.add_argument("--dsn", default=DEFAULT_DSN)
    ap.add_argument("--schema", default="dw", help="schema of FACT_REVIEW, the warehouse puts it in dw")
    ap.add_argument("--table", default="fact_review")
    ap.add_argument("--keep-others", action="store_true", help="don't clear rows the file doesn't cover")
    args = ap.parse_args()
    pred = read_predictions(args.file, args.splits)
    arm = args.arm or arm_from_path(args.file)
    with psycopg.connect(args.dsn) as conn:
        print(load(conn, pred, arm, args.table, args.schema, args.keep_others))


if __name__ == "__main__":
    main()
