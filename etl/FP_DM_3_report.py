# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - recovery counts, load counts and OLAP output
#
# How I report on the warehouse:
# - etl_recovery.md compares each dirty field as delivered with the same field after the ETL, row by row.
#   It also counts the converted prices by currency against the annual exchange rates, and the rows of dim_roaster before
#   and after the roaster names were conformed.
# - load_counts.md gives the row count of every staging and warehouse table, along with the checks that tie them together.
# - Each OLAP query in sql/FP_DM_4_olap.sql is run on its own, and it's saved with its SQL and output in results/warehouse/olap/.

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT, SQL_DIR, connect, md_table, query


# 1. ROWS RECOVERED PER DIRTY FIELD

def recovery_tables(conn):
    totals = query("""
        SELECT
            (SELECT COUNT(*) FROM staging.raw_review)       AS raw_rows,
            (SELECT COUNT(*) FROM staging.conformed_review) AS conformed_rows,
            (SELECT COUNT(*) FROM staging.rejected_review)  AS rejected_rows
    """, conn)

    # "As delivered" refers to raw values that a GROUP BY or an AVG (average) could use immediately, without cleaning.
    # Price, agtron and review_date arrive as text, so none of them can be averaged or sorted that way.
    # An origin can be grouped by country as delivered only when the whole value is already a bare country name.
    summary = query("""
        WITH r AS (SELECT * FROM staging.raw_review),
             c AS (SELECT * FROM staging.conformed_review)
        SELECT 'est_price -> price_per_100g (USD)' AS field,
               (SELECT COUNT(*) FROM r WHERE NULLIF(TRIM(est_price), '') IS NOT NULL AND UPPER(TRIM(est_price)) NOT IN ('NA', 'N/A')) AS has_text,
               0 AS usable_as_delivered,
               (SELECT COUNT(*) FROM c WHERE price_per_100g_usd IS NOT NULL) AS usable_after_etl
        UNION ALL
        SELECT 'est_price -> price_per_100g (any currency)',
               (SELECT COUNT(*) FROM r WHERE NULLIF(TRIM(est_price), '') IS NOT NULL AND UPPER(TRIM(est_price)) NOT IN ('NA', 'N/A')),
               0,
               (SELECT COUNT(*) FROM c WHERE price_per_100g_local IS NOT NULL)
        UNION ALL
        SELECT 'agtron -> agtron_bean and agtron_ground (both)',
               (SELECT COUNT(*) FROM r WHERE NULLIF(TRIM(agtron), '') IS NOT NULL), 0,
               (SELECT COUNT(*) FROM c WHERE agtron_bean IS NOT NULL AND agtron_ground IS NOT NULL)
        UNION ALL
        SELECT 'agtron -> at least one reading',
               (SELECT COUNT(*) FROM r WHERE NULLIF(TRIM(agtron), '') IS NOT NULL), 0,
               (SELECT COUNT(*) FROM c WHERE agtron_bean IS NOT NULL OR agtron_ground IS NOT NULL)
        UNION ALL
        SELECT 'coffee_origin -> one country (single origin)',
               (SELECT COUNT(*) FROM r WHERE NULLIF(TRIM(coffee_origin), '') IS NOT NULL),
               (SELECT COUNT(*) FROM r WHERE TRIM(TRAILING '.' FROM TRIM(coffee_origin)) IN
                    (SELECT DISTINCT origin_country FROM c WHERE origin_type = 'single')),
               (SELECT COUNT(*) FROM c WHERE origin_type = 'single')
        UNION ALL
        SELECT 'coffee_origin -> region named as well',
               (SELECT COUNT(*) FROM r WHERE NULLIF(TRIM(coffee_origin), '') IS NOT NULL), 0,
               (SELECT COUNT(*) FROM c WHERE origin_region IS NOT NULL)
        UNION ALL
        SELECT 'coffee_origin -> continent (single or blend)',
               (SELECT COUNT(*) FROM r WHERE NULLIF(TRIM(coffee_origin), '') IS NOT NULL), 0,
               (SELECT COUNT(*) FROM c WHERE origin_continent IS NOT NULL)
        UNION ALL
        SELECT 'roaster_location -> country',
               (SELECT COUNT(*) FROM r WHERE NULLIF(TRIM(roaster_location), '') IS NOT NULL), 0,
               (SELECT COUNT(*) FROM c WHERE roaster_country IS NOT NULL)
        UNION ALL
        SELECT 'roaster_location -> state / province / nation',
               (SELECT COUNT(*) FROM r WHERE NULLIF(TRIM(roaster_location), '') IS NOT NULL), 0,
               (SELECT COUNT(*) FROM c WHERE roaster_state IS NOT NULL)
        UNION ALL
        SELECT 'roaster_location -> city',
               (SELECT COUNT(*) FROM r WHERE NULLIF(TRIM(roaster_location), '') IS NOT NULL), 0,
               (SELECT COUNT(*) FROM c WHERE roaster_city IS NOT NULL)
        UNION ALL
        SELECT 'review_date -> date',
               (SELECT COUNT(*) FROM r WHERE NULLIF(TRIM(review_date), '') IS NOT NULL), 0,
               (SELECT COUNT(*) FROM c WHERE review_date IS NOT NULL)
    """, conn)

    price_reasons = query("""
        SELECT * FROM (SELECT COALESCE(price_reason, CASE WHEN price_per_100g_usd IS NULL THEN 'parsed, no USD rate for ' || price_currency
                                           ELSE 'converted to USD per 100 g' END) AS outcome,
               COUNT(*) AS rows
        FROM staging.conformed_review GROUP BY 1) q ORDER BY rows DESC, outcome COLLATE "C"
    """, conn)
    # in_usd_before counts the prices that were already in US dollars, since those are the ones that didn't need an exchange rate.
    currencies = query("""
        SELECT c.price_currency AS currency,
               COUNT(*) AS rows_parsed,
               COUNT(*) FILTER (WHERE c.price_currency = 'USD') AS in_usd_before,
               COUNT(c.price_per_100g_usd) AS in_usd_now,
               MIN(EXTRACT(YEAR FROM c.review_date))::INT || '-' || MAX(EXTRACT(YEAR FROM c.review_date))::INT AS review_years,
               COUNT(DISTINCT c.fx_year) FILTER (WHERE c.price_currency <> 'USD') AS rates_used,
               ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY c.price_per_100g_usd)::NUMERIC, 2) AS median_usd_per_100g,
               CASE WHEN c.price_currency = 'USD' THEN '(none needed)'
                    ELSE COALESCE(MIN(c.fx_source_url), '(no rate)') END AS rate_source
        FROM staging.conformed_review c
        WHERE c.price_per_100g_local IS NOT NULL
        GROUP BY c.price_currency ORDER BY 2 DESC, c.price_currency COLLATE "C"
    """, conn)
    currency_totals = query("""
        SELECT COUNT(*) AS rows_parsed,
               COUNT(*) FILTER (WHERE price_currency = 'USD') AS in_usd_before,
               COUNT(price_per_100g_usd) AS in_usd_now,
               COUNT(price_per_100g_usd) FILTER (WHERE price_currency <> 'USD') AS converted_from_other_currencies,
               COUNT(*) FILTER (WHERE price_per_100g_usd IS NULL) AS still_without_usd,
               COUNT(DISTINCT fx_source_url) AS source_pages_used
        FROM staging.conformed_review WHERE price_per_100g_local IS NOT NULL
    """, conn)
    agtron_reasons = query("""
        SELECT * FROM (SELECT CASE WHEN agtron_bean IS NOT NULL AND agtron_ground IS NOT NULL THEN 'both readings'
                    WHEN agtron_bean IS NOT NULL THEN 'first reading only'
                    WHEN agtron_ground IS NOT NULL THEN 'second reading only'
                    ELSE 'no reading (blank, NA, 0 or text)' END AS outcome,
               COUNT(*) AS rows
        FROM staging.conformed_review GROUP BY 1) q ORDER BY rows DESC, outcome COLLATE "C"
    """, conn)
    origin_types = query("""
        SELECT * FROM (SELECT origin_type, COALESCE(origin_reason, '') AS reason, COUNT(*) AS rows,
               COUNT(origin_region) AS with_region
        FROM staging.conformed_review GROUP BY 1, 2) q ORDER BY rows DESC, origin_type COLLATE "C", reason COLLATE "C"
    """, conn)
    location_out = query("""
        SELECT * FROM (SELECT CASE WHEN roaster_country IS NULL THEN 'not read: ' || COALESCE(location_reason, '')
                    WHEN roaster_city IS NOT NULL AND roaster_state IS NOT NULL THEN 'city, state, country'
                    WHEN roaster_city IS NOT NULL THEN 'city, country'
                    WHEN roaster_state IS NOT NULL THEN 'state, country'
                    ELSE 'country only' END AS outcome,
               COUNT(*) AS rows
        FROM staging.conformed_review GROUP BY 1) q ORDER BY rows DESC, outcome COLLATE "C"
    """, conn)
    rejected = query("SELECT url, reject_reason, title, roaster_delivered AS roaster, review_date_delivered AS review_date FROM staging.rejected_review ORDER BY url COLLATE \"C\"", conn)

    # dim_roaster with the names as delivered, with only their spacing cleaned up, against the conformed names it's built from now
    roaster_rows = query("""
        WITH loc AS (
            SELECT roaster, roaster_raw,
                   COALESCE(roaster_city, '(unknown)') AS city,
                   COALESCE(roaster_state, CASE WHEN roaster_country IS NULL THEN '(unknown)' ELSE '(none)' END) AS state,
                   COALESCE(roaster_country, '(unknown)') AS country
            FROM staging.conformed_review)
        SELECT 'roaster names' AS measure,
               (SELECT COUNT(DISTINCT roaster_raw) FROM loc) AS before_conforming,
               (SELECT COUNT(DISTINCT roaster) FROM loc) AS after_conforming
        UNION ALL
        SELECT 'dim_roaster rows (roaster at a location)',
               (SELECT COUNT(*) FROM (SELECT DISTINCT roaster_raw, city, state, country FROM loc) x),
               (SELECT COUNT(*) FROM dw.dim_roaster)
        UNION ALL
        SELECT 'reviews whose roaster name changed',
               0,
               (SELECT COUNT(*) FROM loc WHERE roaster <> roaster_raw)
        UNION ALL
        SELECT 'names still on more than one dim_roaster row',
               (SELECT COUNT(*) FROM (SELECT roaster_raw FROM (SELECT DISTINCT roaster_raw, city, state, country FROM loc) x GROUP BY 1 HAVING COUNT(*) > 1) y),
               (SELECT COUNT(*) FROM (SELECT roaster_name FROM dw.dim_roaster GROUP BY 1 HAVING COUNT(*) > 1) y)
    """, conn)
    return (totals, summary, price_reasons, currencies, currency_totals, agtron_reasons, origin_types, location_out,
            rejected, roaster_rows)


def write_recovery(conn):
    (totals, summary, price_reasons, currencies, currency_totals, agtron_reasons, origin_types, location_out,
     rejected, roaster_rows) = recovery_tables(conn)
    roaster_rules = roaster_map_summary(conn)
    ct = currency_totals.iloc[0]
    t = totals.iloc[0]
    summary["recovered"] = summary["usable_after_etl"] - summary["usable_as_delivered"]
    summary["after ETL % of conformed"] = (100 * summary["usable_after_etl"] / t["conformed_rows"]).round(1)
    lines = [
        "# Rows recovered per dirty field",
        "",
        "Made by `etl/FP_DM_3_report.py` from `staging.raw_review` (as delivered) and `staging.conformed_review` (after the ETL).",
        "",
        f"**{int(t['raw_rows']):,} raw rows: {int(t['conformed_rows']):,} conformed and loaded, {int(t['rejected_rows']):,} rejected.**",
        "",
        "## 1. Delivered versus after the ETL",
        "",
        "`has_text` is the rows where the raw field holds anything at all. `usable_as_delivered` is the rows a GROUP BY or AVG could use straight from the raw text. Price, agtron and the date are free text, so that's 0 for them. For origin it's the rows whose whole value is already a bare country name, like `Colombia`. `usable_after_etl` counts conformed rows.",
        "",
        md_table(summary, 1),
        "",
        "## 2. est_price, what happened to each row",
        "",
        md_table(price_reasons),
        "",
        "### Converted to USD, by currency",
        "",
        f"**{int(ct['in_usd_now']):,} of {int(ct['rows_parsed']):,} parsed prices are in USD now, against {int(ct['in_usd_before']):,} before: {int(ct['converted_from_other_currencies']):,} more, converted from {len(currencies) - 1} other currencies. {int(ct['still_without_usd']):,} parsed prices are left without a USD value.**",
        "",
        "Each foreign price converts at its currency's annual average rate for the year the review was published, from `etl/fx_rates_annual.csv` (Federal Reserve H.10 via FRED, or the World Bank's official rate where H.10 doesn't cover the currency). The rate, its year and its `source_url` sit beside every converted price in `staging.conformed_review` (`fx_usd_per_unit`, `fx_year`, `fx_source_url`), and the source and currency sit beside `price_per_100g` in `dw.fact_review`. `in_usd_before` counts the prices that were already in US dollars. `rates_used` is how many different years' rates a currency needed.",
        "",
        md_table(currencies),
        "",
        "## 3. agtron",
        "",
        md_table(agtron_reasons),
        "",
        "## 4. coffee_origin",
        "",
        md_table(origin_types),
        "",
        "## 5. roaster_location",
        "",
        md_table(location_out),
        "",
        "## 6. Rejected rows",
        "",
        f"A row is rejected only when it can't be a fact at all. {len(rejected)} rows were, each for the reason shown.",
        "",
        md_table(rejected),
        "",
        "## 7. Roaster names",
        "",
        "Names are conformed with the reviewed map in `etl/roaster_name_map.csv`. `etl/roaster_candidates.py` groups names that match once case, accents, apostrophes, `&` against `and`, punctuation and spacing are folded, or once suffix words like Coffee, Roasters, Co. or & Tea are dropped. I looked at every group and marked it merge or keep. No similarity score is used. `before_conforming` is the same dimension built from the names as delivered (spacing tidied).",
        "",
        md_table(roaster_rows),
        "",
        "The map, by rule. A merge row's `reviews` are the reviews whose name it changed; the conformed name's own row changes nothing.",
        "",
        md_table(roaster_rules),
        "",
        "A name still on more than one row is a roaster at more than one location: it moved, has two sites, or its city is spelled two ways in `roaster_location` (Madison and Madision). Those are location values, not names, so this step leaves them.",
        "",
    ]
    (RESULTS / "etl_recovery.md").write_text("\n".join(lines))


def roaster_map_summary(conn):
    """Count the rows of etl/roaster_name_map.csv by decision and rule, with how many conformed reviews each group renamed."""
    m = pd.read_csv(ROOT / "etl" / "roaster_name_map.csv", dtype=str, keep_default_na=False)
    n = query("SELECT roaster_raw, COUNT(*) AS reviews FROM staging.conformed_review GROUP BY 1", conn)
    m = m.merge(n, on="roaster_raw", how="left").fillna({"reviews": 0})
    m["changed"] = (m["roaster_raw"] != m["roaster_conformed"]) & (m["decision"] == "merge")
    m["rule"] = m["rule"].where(m["changed"] | (m["decision"] == "keep"), "(the conformed name itself)")
    out = m.groupby(["decision", "rule"], as_index=False).agg(raw_names=("roaster_raw", "size"), reviews=("reviews", "sum"))
    out["reviews"] = out["reviews"].astype(int)
    out["sort"] = out["rule"].eq("(the conformed name itself)")
    out = out.sort_values(["decision", "sort", "raw_names", "rule"], ascending=[False, True, False, True]).drop(columns="sort")
    total = pd.DataFrame([{"decision": "(all)", "rule": "", "raw_names": out["raw_names"].sum(), "reviews": out["reviews"].sum()}])
    return pd.concat([out, total], ignore_index=True)


# 2. LOAD COUNTS

def write_load_counts(conn):
    counts = query("""
        SELECT 'staging' AS schema, 'raw_review' AS table_name, COUNT(*) AS rows FROM staging.raw_review
        UNION ALL SELECT 'staging', 'conformed_review', COUNT(*) FROM staging.conformed_review
        UNION ALL SELECT 'staging', 'rejected_review', COUNT(*) FROM staging.rejected_review
        UNION ALL SELECT 'staging', 'fx_rate_annual', COUNT(*) FROM staging.fx_rate_annual
        UNION ALL SELECT 'dw', 'dim_date', COUNT(*) FROM dw.dim_date
        UNION ALL SELECT 'dw', 'dim_roaster', COUNT(*) FROM dw.dim_roaster
        UNION ALL SELECT 'dw', 'dim_origin', COUNT(*) FROM dw.dim_origin
        UNION ALL SELECT 'dw', 'dim_roast_level', COUNT(*) FROM dw.dim_roast_level
        UNION ALL SELECT 'dw', 'fact_review', COUNT(*) FROM dw.fact_review
    """, conn)
    levels = query("""
        SELECT 'dim_date' AS dimension, 'year' AS level, COUNT(DISTINCT year) AS members FROM dw.dim_date
        UNION ALL SELECT 'dim_date', 'quarter', COUNT(DISTINCT year_quarter) FROM dw.dim_date
        UNION ALL SELECT 'dim_date', 'month', COUNT(*) FROM dw.dim_date
        UNION ALL SELECT 'dim_date', 'months with a review', COUNT(DISTINCT date_key) FROM dw.fact_review
        UNION ALL SELECT 'dim_origin', 'continent', COUNT(DISTINCT continent) FROM dw.dim_origin
        UNION ALL SELECT 'dim_origin', 'country', COUNT(DISTINCT country) FROM dw.dim_origin
        UNION ALL SELECT 'dim_origin', 'region (row)', COUNT(*) FROM dw.dim_origin
        UNION ALL SELECT 'dim_roaster', 'country', COUNT(DISTINCT country) FROM dw.dim_roaster
        UNION ALL SELECT 'dim_roaster', 'state', COUNT(DISTINCT (country, state)) FROM dw.dim_roaster
        UNION ALL SELECT 'dim_roaster', 'city', COUNT(DISTINCT (country, state, city)) FROM dw.dim_roaster
        UNION ALL SELECT 'dim_roaster', 'roaster name', COUNT(DISTINCT roaster_name) FROM dw.dim_roaster
        UNION ALL SELECT 'dim_roaster', 'roaster at a location (row)', COUNT(*) FROM dw.dim_roaster
        UNION ALL SELECT 'dim_roast_level', 'roast level (row)', COUNT(*) FROM dw.dim_roast_level
    """, conn)
    measures = pd.DataFrame(
        [(name, int(query(f"SELECT COUNT({name}) AS n FROM dw.fact_review", conn).iloc[0, 0])) for name in
         ['rating', 'aroma', 'acidity_structure', 'body', 'flavor', 'aftertaste', 'with_milk', 'price_per_100g', 'price_currency', 'price_fx_source_url', 'agtron_bean', 'agtron_ground', 'predicted_rating', 'prediction_arm']],
        columns=["measure", "non_null"])
    checks = query("""
        SELECT 'fact rows = conformed staging rows' AS check_name,
               (SELECT COUNT(*) FROM dw.fact_review) = (SELECT COUNT(*) FROM staging.conformed_review) AS passes
        UNION ALL SELECT 'conformed + rejected = raw rows',
               (SELECT COUNT(*) FROM staging.conformed_review) + (SELECT COUNT(*) FROM staging.rejected_review) = (SELECT COUNT(*) FROM staging.raw_review)
        UNION ALL SELECT 'every fact url is a raw url',
               NOT EXISTS (SELECT url FROM dw.fact_review EXCEPT SELECT url FROM staging.raw_review)
        UNION ALL SELECT 'fact urls are unique',
               (SELECT COUNT(DISTINCT url) FROM dw.fact_review) = (SELECT COUNT(*) FROM dw.fact_review)
        UNION ALL SELECT 'every non-USD price has its rate source beside it',
               NOT EXISTS (SELECT 1 FROM dw.fact_review WHERE price_per_100g IS NOT NULL AND price_currency <> 'USD' AND price_fx_source_url IS NULL)
        UNION ALL SELECT 'every converted price has its currency beside it',
               NOT EXISTS (SELECT 1 FROM dw.fact_review WHERE price_per_100g IS NOT NULL AND price_currency IS NULL)
        UNION ALL SELECT 'sum of rating matches staging',
               (SELECT SUM(rating) FROM dw.fact_review) = (SELECT SUM(rating) FROM staging.conformed_review)
    """, conn)
    lines = [
        "# Load counts",
        "",
        "Made by `etl/FP_DM_3_report.py` after `sql/FP_DM_1` to `FP_DM_3` have run.",
        "",
        "## 1. Rows per table",
        "",
        md_table(counts),
        "",
        "## 2. Members per hierarchy level",
        "",
        md_table(levels),
        "",
        "## 3. Non-null measures in fact_review",
        "",
        "`predicted_rating` and `prediction_arm` are 0 here, because notebook 2 fills them in later.",
        "",
        md_table(measures),
        "",
        "## 4. Checks",
        "",
        md_table(checks),
        "",
    ]
    (RESULTS / "load_counts.md").write_text("\n".join(lines))


# 3. OLAP QUERIES

def split_olap(sql_text):
    """Split FP_DM_4_olap.sql on its "-- Qnn. TITLE" lines, giving the id, title, description and SQL of each query."""
    blocks = re.split(r"(?m)^(?=-- Q\d{2}\. )", sql_text)
    out = []
    for block in blocks:
        m = re.match(r"-- (Q\d{2})\. (.+)\n", block)
        if not m:
            continue
        body = block[m.end():]
        desc = [ln[3:].strip() for ln in body.splitlines() if ln.startswith("-- ")]
        sql = "\n".join(ln for ln in body.splitlines() if not ln.startswith("--")).strip()
        out.append((m.group(1), m.group(2).strip(), " ".join(desc), sql))
    return out


def slug(title):
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def run_olap(conn):
    folder = RESULTS / "olap"
    folder.mkdir(parents=True, exist_ok=True)
    with conn.cursor() as cur:
        cur.execute("SET search_path TO dw")
    index = ["# OLAP queries", "", "Each file has the query from `sql/FP_DM_4_olap.sql` and the output it gave. Made by `etl/FP_DM_3_report.py`.", "",
             "| Query | Operation | Rows | File |", "|---|---|---|---|"]
    results = {}
    for qid, title, desc, sql in split_olap((SQL_DIR / "FP_DM_4_olap.sql").read_text()):
        df = query(sql, conn)
        results[qid] = (title, desc, sql, df)
        name = f"{qid.lower()}_{slug(title)}.md"
        text = [f"# {qid}. {title.capitalize()}", "", desc, "", "```sql", sql, "```", "", f"**Output, {len(df):,} rows:**", "", md_table(df), ""]
        (folder / name).write_text("\n".join(text))
        index.append(f"| {qid} | {title.capitalize()} | {len(df):,} | [{name}]({name}) |")
    (folder / "README.md").write_text("\n".join(index) + "\n")
    return results


def main():
    conn = connect()
    try:
        write_recovery(conn)
        write_load_counts(conn)
        results = run_olap(conn)
    finally:
        conn.close()
    print(f"Wrote etl_recovery.md, load_counts.md and {len(results)} OLAP files to {RESULTS}")


if __name__ == "__main__":
    main()
