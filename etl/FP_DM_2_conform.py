# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - conform the staged rows
#
# How I conform the staged rows:
# - I read staging.raw_review, the table that sql/FP_DM_1_staging.sql loaded, so this step doesn't go back to the raw file.
# - Each dirty field goes through its parser in etl/parsers.py. A value that can't be read becomes NULL, and the reason why it failed is kept beside it.
# - A row gets rejected only when it can't be a fact, meaning that it has no numeric rating, no readable date, no roaster or no url.
#   The rejected rows go to a file of their own, so they're kept with the reason instead of just being dropped.
# - Duplicate roaster spellings are merged only when they're marked as merge in the manual lookup list, etl/roaster_name_map.csv,
#   and the name as delivered stays beside the conformed one in roaster_raw.
# - The results are saved as conformed_review.csv and rejected_review.csv in results/warehouse/staging/, and sql/FP_DM_2_conformed.sql loads them.

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, STAGING_OUT, query
from parsers import (clean_roaster_spacing, conform_roaster, is_blank, parse_agtron, parse_origin,
                     parse_price, parse_review_date, parse_roaster_location, parse_score)

ROASTER_MAP_CSV = ROOT / "etl" / "roaster_name_map.csv"

SCORE_COLUMNS = ["rating", "aroma", "acidity_structure", "body", "flavor", "aftertaste", "with_milk"]


# 1. READ THE ROASTER LOOKUP LIST

def load_roaster_map(path=ROASTER_MAP_CSV):
    """Give {raw name: conformed name} for the rows I marked as merge. The rows marked as keep, and the conformed names themselves, don't change anything."""
    m = pd.read_csv(path, dtype=str, keep_default_na=False)
    bad = m[~m["decision"].isin(["merge", "keep"])]
    if len(bad):
        raise ValueError(f"{len(bad)} rows in {path.name} aren't reviewed yet (decision must be merge or keep)")
    m = m[m["decision"] == "merge"]
    return dict(zip(m["roaster_raw"], m["roaster_conformed"]))


ROASTER_MAP = load_roaster_map()


# 2. CONFORM ONE ROW

def conform_row(row, roaster_map=ROASTER_MAP):
    out = {"url": row["url"]}
    for col in SCORE_COLUMNS:
        out[col] = parse_score(row[col])
    out["review_date"] = parse_review_date(row["review_date"])
    out["roast_level"] = None if is_blank(row["roast_level"]) else row["roast_level"].strip()
    out["roaster"] = conform_roaster(row["roaster"], roaster_map)
    out["roaster_raw"] = clean_roaster_spacing(row["roaster"]) # Only the spacing is cleaned up here, so the name used in the lookup list stays visible

    loc = parse_roaster_location(row["roaster_location"])
    out.update(roaster_location_raw=row["roaster_location"], roaster_city=loc["city"], roaster_state=loc["state"],
               roaster_country=loc["country"], location_reason=loc["reason"])

    org = parse_origin(row["coffee_origin"])
    out.update(coffee_origin_raw=row["coffee_origin"], origin_type=org["origin_type"], origin_region=org["region"],
               origin_country=org["country"], origin_continent=org["continent"], origin_reason=org["reason"])

    price = parse_price(row["est_price"], loc["country"]) # The roaster's country decides what ¥ and an amount with no currency sign mean
    out.update(est_price_raw=row["est_price"], price_currency=price["currency"], price_amount=price["amount"],
               price_grams=price["grams"], price_per_100g_local=price["price_per_100g_local"], price_reason=price["reason"])

    ag = parse_agtron(row["agtron"])
    out.update(agtron_raw=row["agtron"], agtron_bean=ag["agtron_bean"], agtron_ground=ag["agtron_ground"], agtron_reason=ag["reason"])

    reasons = []
    if not isinstance(row["url"], str) or not row["url"].strip():
        reasons.append("no url")
    if out["rating"] is None:
        reasons.append(f"rating not numeric ({row['rating']})")
    if out["review_date"] is None:
        reasons.append("review_date not read")
    if out["roaster"] is None:
        reasons.append("no roaster")
    out["reject_reason"] = "; ".join(reasons) or None
    return out


# 3. CONFORM THE WHOLE STAGING TABLE

def conform(raw):
    rows = pd.DataFrame([conform_row(r) for r in raw.to_dict("records")])
    rejected = rows[rows["reject_reason"].notna()].copy()
    conformed = rows[rows["reject_reason"].isna()].drop(columns="reject_reason")
    return conformed, rejected


def main():
    raw = query("SELECT * FROM staging.raw_review")
    conformed, rejected = conform(raw)
    STAGING_OUT.mkdir(parents=True, exist_ok=True)
    conformed.to_csv(STAGING_OUT / "conformed_review.csv", index=False)
    rejected.merge(raw, on="url", suffixes=("", "_delivered"))[["url", "reject_reason", "rating_delivered", "title", "roaster_delivered", "review_date_delivered"]] \
        .to_csv(STAGING_OUT / "rejected_review.csv", index=False)
    print(f"staging.raw_review rows: {len(raw):,}")
    print(f"conformed rows:          {len(conformed):,}")
    print(f"rejected rows:           {len(rejected):,}")


if __name__ == "__main__":
    main()
