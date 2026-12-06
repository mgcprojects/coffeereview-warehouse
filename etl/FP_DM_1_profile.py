# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - profile the raw file
#
# How I profile the raw file:
# - I read data/raw/reviews_feb_2023.csv with every column as plain text, so that values like "NA" and "NR" get counted instead of hidden.
# - A null is an empty cell. Placeholder text like "NA", "NR" or "Not disclosed" is counted on its own line, because it isn't empty but it isn't a value either.
# - To see the formats of each dirty field, I turn every value into its shape. For price and Agtron the digits become 9 and the words become A, while for origin and location each comma segment gets a type.
# - The profile is saved to results/warehouse/profile.md, and nothing in the raw file is changed.

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW_CSV, RESULTS, md_table, read_raw_csv
from parsers import agtron_shape, location_shape, origin_shape, price_shape

PLACEHOLDERS = {"na", "nr", "n/a", "not disclosed", "not disclosed.", "not available", "not available.", "/", "na/na"}


# 1. EMPTY CELLS PER COLUMN

def null_table(df):
    rows = []
    for col in df.columns:
        v = df[col]
        empty = int(v.isna().sum())
        placeholder = int(v.dropna().str.strip().str.lower().isin(PLACEHOLDERS).sum())
        rows.append({"column": col, "empty": empty, "empty %": round(100 * empty / len(df), 1),
                     "placeholder text": placeholder, "usable %": round(100 * (len(df) - empty - placeholder) / len(df), 1)})
    return pd.DataFrame(rows)


# 2. RATING DISTRIBUTION

def rating_tables(df):
    r = df["rating"]
    numeric = pd.to_numeric(r, errors="coerce")
    summary = pd.DataFrame([{"rows": len(r), "numeric": int(numeric.notna().sum()), "not rated (NR)": int((r == "NR").sum()),
                             "min": numeric.min(), "median": numeric.median(), "mean": round(numeric.mean(), 2),
                             "std": round(numeric.std(), 2), "max": numeric.max()}])
    bins = [0, 79, 84, 89, 92, 94, 100]
    labels = ["below 80", "80-84", "85-89", "90-92", "93-94", "95 and up"]
    banded = pd.cut(numeric, bins=bins, labels=labels).value_counts().reindex(labels).rename_axis("rating range").reset_index(name="reviews")
    banded["share %"] = (100 * banded["reviews"] / numeric.notna().sum()).round(1)
    by_value = numeric.value_counts().sort_index().rename_axis("rating").reset_index(name="reviews")
    by_value["rating"] = by_value["rating"].astype(int)
    return summary, banded, by_value


# 3. FORMATS OF THE FOUR DIRTY FIELDS

def shape_table(series, shape_fn, label):
    shapes = series.map(shape_fn)
    examples = series.groupby(shapes).agg(lambda s: s.dropna().iloc[0] if s.notna().any() else "")
    out = shapes.value_counts().rename_axis(label).reset_index(name="rows")
    out["example"] = out[label].map(examples)
    return out


def currency_table(series):
    marks = series.dropna().str.extract(r"^([^\d]*)")[0].str.strip().replace("", "(none)")
    return marks.value_counts().rename_axis("text before the amount").reset_index(name="rows")


def unit_table(series):
    unit = series.dropna().str.replace(r"^[^/]*/", "", regex=True).str.replace(r"[\d.,]+", "9", regex=True).str.strip()
    unit = unit.str.replace(r"\s*[;(].*$", "", regex=True)
    return unit.value_counts().rename_axis("unit text after the slash").reset_index(name="rows")


# 4. SAVE THE PROFILE

def main():
    df = read_raw_csv()
    nulls = null_table(df)
    summary, banded, by_value = rating_tables(df)
    lines = [
        "# Profile of the raw CoffeeReview archive",
        "",
        f"Source: `{RAW_CSV.relative_to(RAW_CSV.parents[2])}`, read with every column as text. Made by `etl/FP_DM_1_profile.py`.",
        "",
        f"**{len(df):,} rows, {df.shape[1]} columns, {df['url'].nunique():,} distinct urls.** The url is unique on every row, so it works as the natural key.",
        "",
        "## 1. Null rate per column",
        "",
        "Empty is a blank cell. Placeholder text is a cell that holds `NA`, `NR`, `/`, `Not disclosed` or `Not available` instead of a value.",
        "",
        md_table(nulls, 1),
        "",
        "## 2. Rating distribution",
        "",
        md_table(summary, 2),
        "",
        md_table(banded, 1),
        "",
        "Every rating value with its count:",
        "",
        md_table(by_value),
        "",
        "## 3. est_price formats",
        "",
        "Shape: digits become `9` and any word of two letters or more becomes `A`, so `$18.00/12 ounces` reads `$9.9/9 A`. Every shape is listed.",
        "",
        md_table(shape_table(df["est_price"], price_shape, "shape")),
        "",
        "The currency marks, the text before the amount:",
        "",
        md_table(currency_table(df["est_price"])),
        "",
        "The units, the text after the slash with numbers as `9` and any note in brackets or after a `;` cut off:",
        "",
        md_table(unit_table(df["est_price"])),
        "",
        "## 4. agtron formats",
        "",
        md_table(shape_table(df["agtron"], agtron_shape, "shape")),
        "",
        f"`0/0` appears {int((df['agtron'] == '0/0').sum())} times and a 0 on one side {int(df['agtron'].fillna('').str.match(r'^0/|/0$').sum())} times in all. I read 0 as not measured.",
        "",
        "## 5. coffee_origin formats",
        "",
        "Each comma segment is typed: `Country` is a country name on its own, `Direction Country` is like `southern Ethiopia`, `Growing region` has the words growing region or district, `Admin area` is a department, province, state, county, zone or region, `World region` is like `East Africa`, and `Place` is anything else. A value with `;` is a list of places.",
        "",
        md_table(shape_table(df["coffee_origin"], origin_shape, "shape")),
        "",
        "## 6. roaster_location formats",
        "",
        "Each comma segment is typed against my lists of US states, Canadian provinces, UK nations and countries. `City/other` is anything else.",
        "",
        md_table(shape_table(df["roaster_location"], location_shape, "shape")),
        "",
        "## 7. review_date format",
        "",
        f"Every one of the {df['review_date'].notna().sum():,} values is a month name and a four-digit year, like `{df['review_date'].iloc[0]}`. There's no day, so the date dimension's grain is the month.",
        "",
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "profile.md").write_text("\n".join(lines))
    print(f"Wrote {RESULTS / 'profile.md'}")


if __name__ == "__main__":
    main()
