-- Name:         Mauricio Gonzalez
-- Class:        CS 7050 Data Warehouse and Mining
-- Term:         Fall 2026
-- Instructor:   Ferosh Jacob
-- Assignment:   Final Project - staging layer
--
-- How I load the raw data:
-- This is the first layer of the ETL, a raw staging layer that imports the CSV file just as it's obtained, storing all columns as plain text.
-- It's a persistent staging table, meaning that the full archive gets reloaded on each run and not just the new rows.

DROP SCHEMA IF EXISTS dw CASCADE;
DROP SCHEMA IF EXISTS staging CASCADE;
CREATE SCHEMA staging;
SET search_path TO staging;


-- 1. RAW_REVIEW
-- The table has the same 19 columns as the CSV file, in the same order.
CREATE TABLE raw_review (
    title              TEXT,
    rating             TEXT,
    acidity_structure  TEXT,
    aftertaste         TEXT,
    aroma              TEXT,
    body               TEXT,
    flavor             TEXT,
    with_milk          TEXT,
    agtron             TEXT,
    blind_assessment   TEXT,
    bottom_line        TEXT,
    coffee_origin      TEXT,
    est_price          TEXT,
    notes              TEXT,
    review_date        TEXT,
    roast_level        TEXT,
    roaster            TEXT,
    roaster_location   TEXT,
    url                TEXT
);


-- 2. LOAD THE CSV FILE
-- This is a plain COPY written as \copy, so that it reads the file from my machine and not from the server's.
\copy raw_review FROM 'data/raw/reviews_feb_2023.csv' WITH (FORMAT csv, HEADER true)


-- 3. CHECK THE LOAD
-- The load should give 7,041 rows and 7,041 distinct urls.
SELECT COUNT(*) AS raw_rows, COUNT(DISTINCT url) AS distinct_urls FROM raw_review;
