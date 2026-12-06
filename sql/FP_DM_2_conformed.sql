-- Name:         Mauricio Gonzalez
-- Class:        CS 7050 Data Warehouse and Mining
-- Term:         Fall 2026
-- Instructor:   Ferosh Jacob
-- Assignment:   Final Project - conformed staging tables
--
-- How I load the conformed rows:
-- etl/FP_DM_2_conform.py saves the conformed and rejected rows as CSV files, and this file loads them back into staging.
-- To be able to accurately compare the prices, the conversion into USD happens here, using each currency's average rate for the review's year
-- from etl/fx_rates_annual.csv. The rate, its year and its source_url stay beside every converted price so that it can be traced.
-- If the file has no rate for a currency in that year, the price stays NULL in USD.

SET search_path TO staging;
DROP TABLE IF EXISTS conformed_review, rejected_review, fx_rate_annual;


-- 1. FX_RATE_ANNUAL
-- One row per currency and year from 2009 to 2023, with the USD value of one unit of it and the page the rate came from.
-- The rates are the Federal Reserve's H.10 annual averages via FRED for 12 currencies, and the World Bank's official exchange rate for the four that H.10 doesn't cover (IDR, LAK, GTQ and AED).
-- USD isn't in the file, because a price that's already in USD converts at 1 and doesn't need a source.
CREATE TABLE fx_rate_annual (
    currency      TEXT     NOT NULL,
    year          INT      NOT NULL,
    usd_per_unit  NUMERIC  NOT NULL,
    source_url    TEXT     NOT NULL,
    note          TEXT,
    CONSTRAINT pk_fx_rate_annual PRIMARY KEY (currency, year),
    CONSTRAINT ck_fx_rate_annual_positive CHECK (usd_per_unit > 0)
);

\copy fx_rate_annual FROM 'etl/fx_rates_annual.csv' WITH (FORMAT csv, HEADER true)


-- 2. CONFORMED_REVIEW
-- One row per review that passed the checks. The raw values and the cleaned values are kept side by side, so that every result can be traced.
CREATE TABLE conformed_review (
    url                    TEXT     NOT NULL,
    rating                 NUMERIC  NOT NULL,
    aroma                  NUMERIC,
    acidity_structure      NUMERIC,
    body                   NUMERIC,
    flavor                 NUMERIC,
    aftertaste             NUMERIC,
    with_milk              NUMERIC,
    review_date            DATE     NOT NULL,
    roast_level            TEXT,
    roaster                TEXT     NOT NULL,
    roaster_raw            TEXT     NOT NULL,
    roaster_location_raw   TEXT,
    roaster_city           TEXT,
    roaster_state          TEXT,
    roaster_country        TEXT,
    location_reason        TEXT,
    coffee_origin_raw      TEXT,
    origin_type            TEXT     NOT NULL,
    origin_region          TEXT,
    origin_country         TEXT,
    origin_continent       TEXT,
    origin_reason          TEXT,
    est_price_raw          TEXT,
    price_currency         TEXT,
    price_amount           NUMERIC,
    price_grams            NUMERIC,
    price_per_100g_local   NUMERIC,
    price_reason           TEXT,
    agtron_raw             TEXT,
    agtron_bean            NUMERIC,
    agtron_ground          NUMERIC,
    agtron_reason          TEXT,
    price_per_100g_usd     NUMERIC,
    fx_year                INT,
    fx_usd_per_unit        NUMERIC,
    fx_source_url          TEXT,
    CONSTRAINT pk_conformed_review PRIMARY KEY (url)
);

-- price_per_100g_usd and the three fx_ columns come last and aren't in the CSV file, so the list of columns leaves them out
\copy conformed_review (url, rating, aroma, acidity_structure, body, flavor, aftertaste, with_milk, review_date, roast_level, roaster, roaster_raw, roaster_location_raw, roaster_city, roaster_state, roaster_country, location_reason, coffee_origin_raw, origin_type, origin_region, origin_country, origin_continent, origin_reason, est_price_raw, price_currency, price_amount, price_grams, price_per_100g_local, price_reason, agtron_raw, agtron_bean, agtron_ground, agtron_reason) FROM 'results/warehouse/staging/conformed_review.csv' WITH (FORMAT csv, HEADER true)


-- 3. CONVERT TO USD
-- The prices in USD convert first, at 1, and then every other currency at its rate for the year the review was published.
UPDATE conformed_review
SET    price_per_100g_usd = ROUND(price_per_100g_local, 4),
       fx_year            = EXTRACT(YEAR FROM review_date)::INT,
       fx_usd_per_unit    = 1
WHERE  price_currency = 'USD'
  AND  price_per_100g_local IS NOT NULL;

UPDATE conformed_review c
SET    price_per_100g_usd = ROUND(c.price_per_100g_local * f.usd_per_unit, 4),
       fx_year            = f.year,
       fx_usd_per_unit    = f.usd_per_unit,
       fx_source_url      = f.source_url
FROM   fx_rate_annual f
WHERE  f.currency = c.price_currency
  AND  f.year     = EXTRACT(YEAR FROM c.review_date)::INT
  AND  c.price_per_100g_local IS NOT NULL;


-- 4. REJECTED_REVIEW
-- The rows that can't be a fact and the reason why, kept in a table of their own instead of being dropped.
CREATE TABLE rejected_review (
    url                    TEXT  NOT NULL,
    reject_reason          TEXT  NOT NULL,
    rating_delivered       TEXT,
    title                  TEXT,
    roaster_delivered      TEXT,
    review_date_delivered  TEXT,
    CONSTRAINT pk_rejected_review PRIMARY KEY (url)
);

\copy rejected_review FROM 'results/warehouse/staging/rejected_review.csv' WITH (FORMAT csv, HEADER true)


-- 5. CHECK THE SPLIT AND THE CONVERSION
-- The conformed and rejected rows have to add up to the 7,041 raw rows.
-- A parsed price that's still NULL in USD means the rate file doesn't cover that currency and year, so this count should be 0.
SELECT (SELECT COUNT(*) FROM raw_review)       AS raw_rows,
       (SELECT COUNT(*) FROM conformed_review) AS conformed_rows,
       (SELECT COUNT(*) FROM rejected_review)  AS rejected_rows,
       (SELECT COUNT(*) FROM conformed_review WHERE price_per_100g_local IS NOT NULL AND price_per_100g_usd IS NULL) AS priced_without_rate;
