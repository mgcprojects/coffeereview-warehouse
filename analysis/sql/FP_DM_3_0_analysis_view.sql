-- Name:         Mauricio Gonzalez
-- Class:        CS 7050 Data Warehouse and Mining
-- Term:         Fall 2026
-- Instructor:   Ferosh Jacob
-- Assignment:   Final Project - the analysis schema and its one flat view
--
-- How I set up the analysis:
-- Everything I add goes in its own schema, analysis, so the dw and staging schemas of the warehouse are only read and never changed.
-- v_review is the only place that knows the column names of the warehouse. It reads dw.v_review_cube, which is the star flattened into one view.
-- colombia_area is the place a review names just before "Colombia" in the raw origin text, which section 2 explains.
-- review_cluster, split and prediction start out empty. The Python scripts fill them in, and then the numbered query files read them.

DROP SCHEMA IF EXISTS analysis CASCADE;
CREATE SCHEMA analysis;
SET search_path TO analysis, dw;


-- 1. V_REVIEW
-- One row per review, with the fact and its four dimensions, plus the raw origin text from staging for the Colombia analysis.
-- price_per_100g is in USD per 100 g, just as the warehouse loaded it.
-- Every text column is set to the C collation, so that ORDER BY, GROUP BY and STRING_AGG sort the same way regardless of a computer's regional database setting (en_US sorts urls differently from C.UTF-8).
-- price_band has the same definition as in the warehouse, the quartiles of the USD price, and it's worked out again here with the url in the C collation to break a tie for the same reason.
CREATE VIEW v_review AS
SELECT
    c.url                          COLLATE "C" AS url,
    c.year, c.quarter,
    c.year_quarter                 COLLATE "C" AS year_quarter,
    c.month,
    c.year_month                   COLLATE "C" AS year_month,
    c.roaster_name                 COLLATE "C" AS roaster_name,
    c.roaster_city                 COLLATE "C" AS roaster_city,
    c.roaster_state                COLLATE "C" AS roaster_state,
    c.roaster_country              COLLATE "C" AS roaster_country,
    c.origin_type                  COLLATE "C" AS origin_type,
    c.origin_region                COLLATE "C" AS origin_region,
    c.origin_country               COLLATE "C" AS origin_country,
    c.origin_continent             COLLATE "C" AS origin_continent,
    c.roast_level                  COLLATE "C" AS roast_level,
    c.roast_order,
    c.rating, c.aroma, c.acidity_structure, c.body, c.flavor, c.aftertaste,
    c.price_per_100g, c.agtron_bean, c.agtron_ground,
    CASE WHEN c.price_per_100g IS NULL THEN '(no USD price)'
         ELSE 'P' || NTILE(4) OVER (PARTITION BY c.price_per_100g IS NULL ORDER BY c.price_per_100g, c.url COLLATE "C")
    END                            COLLATE "C" AS price_band,
    s.coffee_origin_raw            COLLATE "C" AS coffee_origin_raw
FROM dw.v_review_cube c
JOIN staging.conformed_review s ON s.url = c.url;


-- 2. V_COLOMBIA
-- For Colombia, the warehouse's origin_region mixes departments (Huila) with towns inside them (Pitalito, San Agustin), so the same area is split across rows.
-- The raw text usually names the larger area last, like "Pitalito growing region, Huila Department, Colombia".
-- To solve this, colombia_area is the part just before "Colombia", without the words Department, State and growing region.
-- Direction words ("south-central Colombia", "Southern Tolima") are taken off too, since they aren't a place.
-- A raw value with nothing before Colombia, or with Colombia first ("Colombia. All coffee..."), becomes (not named).
-- Two raw values have a ? where the scrape lost an accented letter and two are misspelled, so I put those four back by hand.
CREATE VIEW v_colombia AS
WITH parts AS (
    SELECT v.*,
           REGEXP_REPLACE(v.coffee_origin_raw,
                          '\s*,?\s*([a-z-]*(north|south|east|west|central|center)[a-z-]*\s+)*Colombia\.?\s*$', '', 'i') AS before_colombia
    FROM v_review v
    WHERE v.origin_country = 'Colombia'
      AND v.origin_type = 'single'
),
area AS (
    SELECT p.*,
           TRIM(REGEXP_REPLACE(
                    REGEXP_REPLACE(
                        REGEXP_REPLACE(p.before_colombia, '^.*,\s*', ''),
                        '\s*\m(growing region|region|department|state|province|dept\.?)\M\s*', ' ', 'gi'),
                    '^\s*(southern|northern|eastern|western|central)\s+', '', 'i')) AS last_part
    FROM parts p
)
SELECT a.*,
       CASE
           WHEN a.before_colombia IS NULL OR a.last_part = '' OR a.coffee_origin_raw ~* '^\s*Colombia' THEN '(not named)'
           WHEN a.last_part = 'Nari?o' THEN 'Narino'
           WHEN a.last_part = 'San Agust?n' THEN 'San Agustin'
           WHEN a.last_part = 'Valle de Cauca' THEN 'Valle del Cauca'
           WHEN a.last_part = 'Antoquia' THEN 'Antioquia'
           ELSE TRANSLATE(a.last_part, 'áéíóúñÁÉÍÓÚÑ', 'aeiounAEIOUN')
       END AS colombia_area
FROM area a;


-- 3. TABLES THE PYTHON SCRIPTS FILL
-- review_cluster has one row per review, run and method at the chosen k, and FP_DM_3_1_clustering.py fills it in. cluster_rank is the number of the cluster, where 1 has the highest mean rating, and tree_node is where bisecting K-means made it.
-- split holds data/splits/split_v1.csv, the split that every model uses.
-- prediction has one row per review and arm, from the prediction files of Naive Bayes and the three language-model arms.
CREATE TABLE review_cluster (
    url           TEXT  COLLATE "C"  NOT NULL,
    feature_set   TEXT  COLLATE "C"  NOT NULL,
    method        TEXT  COLLATE "C"  NOT NULL,
    k             INT                NOT NULL,
    cluster_rank  INT                NOT NULL,
    tree_node     TEXT  COLLATE "C"  NOT NULL,
    CONSTRAINT pk_review_cluster PRIMARY KEY (url, feature_set, method, k)
);

CREATE TABLE split (
    url    TEXT  COLLATE "C"  NOT NULL,
    split  TEXT  COLLATE "C"  NOT NULL,
    CONSTRAINT pk_split PRIMARY KEY (url)
);

CREATE TABLE prediction (
    url               TEXT     COLLATE "C"  NOT NULL,
    arm               TEXT     COLLATE "C"  NOT NULL,
    split             TEXT     COLLATE "C",
    predicted_rating  NUMERIC               NOT NULL,
    predicted_band    TEXT     COLLATE "C",
    CONSTRAINT pk_prediction PRIMARY KEY (url, arm)
);


-- 4. CHECK
-- The view has to hold every row of the fact table, and every Colombian single origin has to get an area.
SELECT (SELECT COUNT(*) FROM dw.fact_review)  AS fact_rows,
       (SELECT COUNT(*) FROM v_review)        AS view_rows,
       (SELECT COUNT(*) FROM v_colombia)      AS colombia_single_origin_rows;
