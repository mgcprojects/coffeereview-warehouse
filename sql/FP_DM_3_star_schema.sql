-- Name:         Mauricio Gonzalez
-- Class:        CS 7050 Data Warehouse and Mining
-- Term:         Fall 2026
-- Instructor:   Ferosh Jacob
-- Assignment:   Final Project - star schema
--
-- How I built the star schema:
-- The database is organized around a central fact table, fact_review, where each row is a single published review and the url is its natural key.
-- Four dimensions sit around it, which are dim_date, dim_roaster, dim_origin and dim_roast_level.
-- The star schema is loaded from staging.conformed_review, so only the cleaned-up records reach the warehouse.
-- A missing value shows as (unknown), (none) or (not stated), so that it doesn't drop out of a GROUP BY.

DROP SCHEMA IF EXISTS dw CASCADE;
CREATE SCHEMA dw;
SET search_path TO dw, staging;


-- 1. DIM_DATE
-- Since the date of a review is only a month and a year, the grain of this dimension is the month.
-- date_key is the month as YYYYMM, and the hierarchy goes from month to quarter to year.
CREATE TABLE dim_date (
    date_key       INT   NOT NULL,
    month_start    DATE  NOT NULL,
    year           INT   NOT NULL,
    quarter        INT   NOT NULL,
    quarter_label  TEXT  NOT NULL,
    year_quarter   TEXT  NOT NULL,
    month          INT   NOT NULL,
    month_name     TEXT  NOT NULL,
    year_month     TEXT  NOT NULL,
    CONSTRAINT pk_dim_date       PRIMARY KEY (date_key),
    CONSTRAINT uq_dim_date_month UNIQUE (month_start)
);

INSERT INTO dim_date
SELECT
    TO_CHAR(d, 'YYYYMM')::INT,
    d::DATE,
    EXTRACT(YEAR    FROM d)::INT,
    EXTRACT(QUARTER FROM d)::INT,
    'Q' || EXTRACT(QUARTER FROM d)::INT,
    TO_CHAR(d, 'YYYY') || '-Q' || EXTRACT(QUARTER FROM d)::INT,
    EXTRACT(MONTH   FROM d)::INT,
    TRIM(TO_CHAR(d, 'Month')),
    TO_CHAR(d, 'YYYY-MM')
FROM GENERATE_SERIES(DATE '1997-01-01', DATE '2023-12-01', INTERVAL '1 month') AS d;


-- 2. DIM_ROASTER
-- One row per roaster at one location, with a hierarchy that goes from city to state to country.
-- roaster_name is the conformed name from etl/roaster_name_map.csv, so "Café Grumpy" and "Cafe Grumpy" are one roaster.
-- A roaster that moved, or whose city is spelled in two ways in the archive, still gets one row per location.
-- state is the US state, the Canadian province or the UK nation, and it's (none) for the countries that the archive doesn't split.
CREATE TABLE dim_roaster (
    roaster_key    SERIAL  NOT NULL,
    roaster_name   TEXT    NOT NULL,
    city           TEXT    NOT NULL,
    state          TEXT    NOT NULL,
    country        TEXT    NOT NULL,
    CONSTRAINT pk_dim_roaster PRIMARY KEY (roaster_key),
    CONSTRAINT uq_dim_roaster UNIQUE (roaster_name, city, state, country)
);

-- COLLATE "C" on the sorted columns keeps the SERIAL keys in the same order, regardless of a computer's regional database setting.
INSERT INTO dim_roaster (roaster_name, city, state, country)
SELECT DISTINCT
    c.roaster COLLATE "C",
    COALESCE(c.roaster_city, '(unknown)') COLLATE "C",
    COALESCE(c.roaster_state, CASE WHEN c.roaster_country IS NULL THEN '(unknown)' ELSE '(none)' END) COLLATE "C",
    COALESCE(c.roaster_country, '(unknown)') COLLATE "C"
FROM staging.conformed_review c
ORDER BY 1, 4, 3, 2;


-- 3. DIM_ORIGIN
-- One row per growing region, with a hierarchy that goes from region to country to continent.
-- A blend of two or more countries gets Blend as its country, under its continent, or under Multiple if it crosses continents.
CREATE TABLE dim_origin (
    origin_key     SERIAL  NOT NULL,
    origin_type    TEXT    NOT NULL,
    region         TEXT    NOT NULL,
    country        TEXT    NOT NULL,
    continent      TEXT    NOT NULL,
    CONSTRAINT pk_dim_origin      PRIMARY KEY (origin_key),
    CONSTRAINT uq_dim_origin      UNIQUE (origin_type, region, country, continent),
    CONSTRAINT ck_dim_origin_type CHECK (origin_type IN ('single', 'blend', 'not_disclosed', 'unknown'))
);

INSERT INTO dim_origin (origin_type, region, country, continent)
SELECT DISTINCT
    c.origin_type COLLATE "C",
    COALESCE(c.origin_region, '(none)') COLLATE "C",
    COALESCE(c.origin_country, CASE c.origin_type WHEN 'not_disclosed' THEN '(not disclosed)' ELSE '(unknown)' END) COLLATE "C",
    COALESCE(c.origin_continent, CASE c.origin_type WHEN 'not_disclosed' THEN '(not disclosed)' ELSE '(unknown)' END) COLLATE "C"
FROM staging.conformed_review c
ORDER BY 4, 3, 2, 1;


-- 4. DIM_ROAST_LEVEL
-- roast_order goes from light to dark, so that a pivot or a chart can sort by it, and 0 is (not stated).
CREATE TABLE dim_roast_level (
    roast_level_key  SERIAL  NOT NULL,
    roast_level      TEXT    NOT NULL,
    roast_order      INT     NOT NULL,
    CONSTRAINT pk_dim_roast_level PRIMARY KEY (roast_level_key),
    CONSTRAINT uq_dim_roast_level UNIQUE (roast_level)
);

INSERT INTO dim_roast_level (roast_level, roast_order)
SELECT r.roast_level,
       CASE r.roast_level
           WHEN 'Light'        THEN 1
           WHEN 'Medium-Light' THEN 2
           WHEN 'Medium'       THEN 3
           WHEN 'Medium-Dark'  THEN 4
           WHEN 'Dark'         THEN 5
           WHEN 'Very Dark'    THEN 6
           ELSE 0
       END
FROM (SELECT DISTINCT COALESCE(roast_level, '(not stated)') AS roast_level FROM staging.conformed_review) r
ORDER BY 2;


-- 5. FACT_REVIEW
-- Each row represents a single published review. The rating and the five component scores are what the reviewer gave.
-- price_per_100g is in USD, converted at the review year's average rate, and it's NULL where the price couldn't be read.
-- Beside it are the currency it was quoted in (price_currency) and the page its rate came from (price_fx_source_url),
-- with no page for a price in USD since it doesn't need a rate (NULL). The rate itself is in staging.fx_rate_annual by currency and year.
-- predicted_rating and prediction_arm stay NULL until the model's predicted ratings get loaded back into the warehouse.
CREATE TABLE fact_review (
    review_key         SERIAL         NOT NULL,
    url                TEXT           NOT NULL,
    date_key           INT            NOT NULL,
    roaster_key        INT            NOT NULL,
    origin_key         INT            NOT NULL,
    roast_level_key    INT            NOT NULL,
    rating             SMALLINT       NOT NULL,
    aroma              NUMERIC(4,1),
    acidity_structure  NUMERIC(4,1),
    body               NUMERIC(4,1),
    flavor             NUMERIC(4,1),
    aftertaste         NUMERIC(4,1),
    with_milk          NUMERIC(4,1),
    price_per_100g     NUMERIC(10,4),
    price_currency     TEXT,
    price_fx_source_url TEXT,
    agtron_bean        NUMERIC(5,1),
    agtron_ground      NUMERIC(5,1),
    predicted_rating   NUMERIC,
    prediction_arm     TEXT,
    CONSTRAINT pk_fact_review        PRIMARY KEY (review_key),
    CONSTRAINT uq_fact_review_url    UNIQUE (url),
    CONSTRAINT fk_fact_date          FOREIGN KEY (date_key)        REFERENCES dim_date (date_key),
    CONSTRAINT fk_fact_roaster       FOREIGN KEY (roaster_key)     REFERENCES dim_roaster (roaster_key),
    CONSTRAINT fk_fact_origin        FOREIGN KEY (origin_key)      REFERENCES dim_origin (origin_key),
    CONSTRAINT fk_fact_roast_level   FOREIGN KEY (roast_level_key) REFERENCES dim_roast_level (roast_level_key)
);

INSERT INTO fact_review
    (url, date_key, roaster_key, origin_key, roast_level_key, rating, aroma, acidity_structure, body, flavor,
     aftertaste, with_milk, price_per_100g, price_currency, price_fx_source_url, agtron_bean, agtron_ground)
SELECT
    c.url,
    TO_CHAR(c.review_date, 'YYYYMM')::INT,
    dr.roaster_key,
    dor.origin_key,
    drl.roast_level_key,
    c.rating,
    c.aroma,
    c.acidity_structure,
    c.body,
    c.flavor,
    c.aftertaste,
    c.with_milk,
    c.price_per_100g_usd,
    CASE WHEN c.price_per_100g_usd IS NOT NULL THEN c.price_currency END,
    c.fx_source_url,
    c.agtron_bean,
    c.agtron_ground
FROM staging.conformed_review c
JOIN dim_roaster dr
  ON  dr.roaster_name = c.roaster
  AND dr.city    = COALESCE(c.roaster_city, '(unknown)')
  AND dr.state   = COALESCE(c.roaster_state, CASE WHEN c.roaster_country IS NULL THEN '(unknown)' ELSE '(none)' END)
  AND dr.country = COALESCE(c.roaster_country, '(unknown)')
JOIN dim_origin dor
  ON  dor.origin_type = c.origin_type
  AND dor.region    = COALESCE(c.origin_region, '(none)')
  AND dor.country   = COALESCE(c.origin_country, CASE c.origin_type WHEN 'not_disclosed' THEN '(not disclosed)' ELSE '(unknown)' END)
  AND dor.continent = COALESCE(c.origin_continent, CASE c.origin_type WHEN 'not_disclosed' THEN '(not disclosed)' ELSE '(unknown)' END)
JOIN dim_roast_level drl
  ON  drl.roast_level = COALESCE(c.roast_level, '(not stated)')
ORDER BY c.review_date, c.url COLLATE "C";

CREATE INDEX ix_fact_date        ON fact_review (date_key);
CREATE INDEX ix_fact_roaster     ON fact_review (roaster_key);
CREATE INDEX ix_fact_origin      ON fact_review (origin_key);
CREATE INDEX ix_fact_roast_level ON fact_review (roast_level_key);


-- 6. V_REVIEW_CUBE
-- This flattens the star into one view for the OLAP queries. price_band splits the reviews that have a USD price into quartiles.
-- Equal prices are split by the character code of their url, so a tie lands in the same band on any computer.
CREATE VIEW v_review_cube AS
SELECT
    f.url,
    d.year, d.quarter, d.year_quarter, d.month, d.month_name, d.year_month,
    r.roaster_name, r.city AS roaster_city, r.state AS roaster_state, r.country AS roaster_country,
    o.origin_type, o.region AS origin_region, o.country AS origin_country, o.continent AS origin_continent,
    rl.roast_level, rl.roast_order,
    f.rating, f.aroma, f.acidity_structure, f.body, f.flavor, f.aftertaste, f.with_milk,
    f.price_per_100g, f.agtron_bean, f.agtron_ground, f.predicted_rating, f.prediction_arm,
    CASE WHEN f.price_per_100g IS NULL THEN '(no USD price)'
         ELSE 'P' || NTILE(4) OVER (PARTITION BY f.price_per_100g IS NULL ORDER BY f.price_per_100g, f.url COLLATE "C")
    END AS price_band
FROM fact_review f
JOIN dim_date        d  ON d.date_key         = f.date_key
JOIN dim_roaster     r  ON r.roaster_key      = f.roaster_key
JOIN dim_origin      o  ON o.origin_key       = f.origin_key
JOIN dim_roast_level rl ON rl.roast_level_key = f.roast_level_key;


-- 7. CHECK THE LOAD
-- The fact table has to hold exactly the same rows as conformed staging.
SELECT (SELECT COUNT(*) FROM staging.conformed_review) AS conformed_rows,
       (SELECT COUNT(*) FROM fact_review)              AS fact_rows;
