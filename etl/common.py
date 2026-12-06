# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - shared paths and the database connection
#
# How I connect to the database:
# - The database is coffee_dw on the local PostgreSQL 16, unless COFFEE_DW_DSN points to another one.
# - Every path is built from the repo root, so the scripts can run from any folder.

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "reviews_feb_2023.csv"
RESULTS = ROOT / "results" / "warehouse"
STAGING_OUT = RESULTS / "staging"
SQL_DIR = ROOT / "sql"
DSN = os.environ.get("COFFEE_DW_DSN", "dbname=coffee_dw")


def connect():
    import psycopg
    return psycopg.connect(DSN, autocommit=True)


def read_raw_csv():
    # Every column comes in as text and only a truly empty cell becomes NaN, so "NA" and "NR" are still there to be counted
    return pd.read_csv(RAW_CSV, dtype=str, keep_default_na=False, na_values=[""])


def query(sql, conn=None):
    own = conn is None
    conn = conn or connect()
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
            cols = [d.name for d in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=cols)
    finally:
        if own:
            conn.close()


def md_table(df, floatfmt=2):
    # Write a Markdown table without needing tabulate, giving the numbers thousands separators and fixed decimals
    import numbers
    from decimal import Decimal

    def cell(v):
        if v is None or (isinstance(v, float) and v != v) or v is pd.NA:
            return ""
        if isinstance(v, (bool,)):
            return str(v)
        if isinstance(v, numbers.Integral):
            return f"{int(v):,}"
        if isinstance(v, (numbers.Real, Decimal)):
            f = float(v)
            if f != f:
                return ""
            return f"{f:,.{floatfmt}f}"
        return str(v).replace("|", "\\|").replace("\n", " ")
    plain = [("year" in str(c).lower()) for c in df.columns] # A year prints as 1997 and not as 1,997
    lines = ["| " + " | ".join(str(c) for c in df.columns) + " |", "|" + "---|" * len(df.columns)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) if p and isinstance(v, numbers.Integral) else cell(v) for v, p in zip(row, plain)) + " |")
    return "\n".join(lines)
