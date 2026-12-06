-- Name:         Mauricio Gonzalez
-- Class:        CS 7050 Data Warehouse and Mining
-- Term:         Fall 2026
-- Instructor:   Ferosh Jacob
-- Assignment:   Final Project - OLAP queries
--
-- How I wrote the OLAP queries:
-- The first seven queries cover the five operations, which are roll-up, drill-down, slice, dice and pivot, over the origin and date categories.
-- The other six answer the sourcing questions, looking at price and score by origin, by roaster region and over time, and at Colombia against the rest.
-- Every query reads dw.v_review_cube, which is the star joined into one view.
-- Prices are in USD per 100 g, so only the reviews with a USD price count toward a price average, and n_priced says how many that is.
-- Each query starts with a "-- Qnn." line, which etl/FP_DM_3_report.py uses to run each one on its own and save it with its output.
-- To guarantee that the results appear in the exact same order regardless of a computer's regional database setting, every query
-- ends its ORDER BY in keys that make each row unique and orders text strictly by character code, which is what COLLATE "C" does.
-- As a result, "(unknown)" and "(not disclosed)" always come before the letters, and a tie in a measure is always broken by name.

SET search_path TO dw;


-- Q01. ROLL-UP ON ORIGIN, COUNTRY TO CONTINENT
-- ROLLUP(continent, country) gives every country, the subtotal of every continent and the grand total in one query.
-- Going from the country rows to the continent rows is the roll-up, one level up the origin hierarchy.
SELECT
    CASE WHEN GROUPING(origin_continent) = 1 THEN '(all)' ELSE origin_continent END AS continent,
    CASE WHEN GROUPING(origin_country) = 1 THEN '(all)' ELSE origin_country END     AS country,
    COUNT(*)                                AS reviews,
    ROUND(AVG(rating), 2)                   AS avg_rating,
    COUNT(price_per_100g)                   AS n_priced,
    ROUND(AVG(price_per_100g), 2)           AS avg_usd_per_100g
FROM v_review_cube
GROUP BY ROLLUP (origin_continent, origin_country)
HAVING COUNT(*) >= 20 OR GROUPING(origin_country) = 1
ORDER BY GROUPING(origin_continent), origin_continent COLLATE "C", GROUPING(origin_country) DESC, reviews DESC,
         origin_country COLLATE "C";


-- Q02. DRILL-DOWN ON ORIGIN, COLOMBIA TO ITS GROWING REGIONS
-- This goes the opposite way of Q01, starting at one country and going down the hierarchy to its regions.
-- A region of (none) means that the review names Colombia but not a region.
SELECT
    CASE WHEN GROUPING(origin_region) = 1 THEN '(all of Colombia)' ELSE origin_region END AS region,
    COUNT(*)                                AS reviews,
    ROUND(AVG(rating), 2)                   AS avg_rating,
    MIN(rating)                             AS min_rating,
    MAX(rating)                             AS max_rating,
    COUNT(price_per_100g)                   AS n_priced,
    ROUND(AVG(price_per_100g), 2)           AS avg_usd_per_100g
FROM v_review_cube
WHERE origin_country = 'Colombia'
GROUP BY ROLLUP (origin_region)
HAVING COUNT(*) >= 5
ORDER BY GROUPING(origin_region), reviews DESC, origin_region COLLATE "C";


-- Q03. ROLL-UP ON DATE, MONTH TO YEAR
-- Every month of reviews is rolled up to its year, with the total of the archive at the bottom.
SELECT
    CASE WHEN GROUPING(year) = 1 THEN '(all)' ELSE year::TEXT END AS year,
    COUNT(*)                                AS reviews,
    ROUND(AVG(rating), 2)                   AS avg_rating,
    COUNT(price_per_100g)                   AS n_priced,
    ROUND(AVG(price_per_100g), 2)           AS avg_usd_per_100g
FROM v_review_cube
GROUP BY ROLLUP (year)
ORDER BY GROUPING(year), year;


-- Q04. DRILL-DOWN ON DATE, 2022 TO QUARTERS AND MONTHS
-- One year is opened up into its quarters and then its months, going down the date hierarchy.
SELECT
    CASE WHEN GROUPING(year_quarter) = 1 THEN '2022 (all)' ELSE year_quarter END AS quarter,
    CASE WHEN GROUPING(month_name) = 1 THEN '(all)' ELSE month_name END          AS month,
    COUNT(*)                                AS reviews,
    ROUND(AVG(rating), 2)                   AS avg_rating,
    COUNT(price_per_100g)                   AS n_priced,
    ROUND(AVG(price_per_100g), 2)           AS avg_usd_per_100g
FROM v_review_cube
WHERE year = 2022
GROUP BY ROLLUP (year_quarter, (month, month_name))
ORDER BY GROUPING(year_quarter), year_quarter COLLATE "C", GROUPING(month_name) DESC, MIN(month);


-- Q05. SLICE ON ROAST LEVEL = MEDIUM-LIGHT
-- One value of one dimension is picked out and then read by continent.
SELECT
    origin_continent                        AS continent,
    COUNT(*)                                AS reviews,
    ROUND(AVG(rating), 2)                   AS avg_rating,
    COUNT(price_per_100g)                   AS n_priced,
    ROUND(AVG(price_per_100g), 2)           AS avg_usd_per_100g
FROM v_review_cube
WHERE roast_level = 'Medium-Light'
GROUP BY origin_continent
ORDER BY reviews DESC, origin_continent COLLATE "C";


-- Q06. DICE ON ORIGIN, ROAST LEVEL AND DATE
-- This takes a sub-cube from three dimensions at once, keeping Colombia, Ethiopia and Kenya with light and medium-light roasts from 2018 to 2022.
SELECT
    origin_country                          AS country,
    roast_level,
    COUNT(*)                                AS reviews,
    ROUND(AVG(rating), 2)                   AS avg_rating,
    COUNT(price_per_100g)                   AS n_priced,
    ROUND(AVG(price_per_100g), 2)           AS avg_usd_per_100g
FROM v_review_cube
WHERE origin_country IN ('Colombia', 'Ethiopia', 'Kenya')
  AND roast_level IN ('Light', 'Medium-Light')
  AND year BETWEEN 2018 AND 2022
GROUP BY origin_country, roast_level, roast_order
ORDER BY origin_country COLLATE "C", roast_order;


-- Q07. PIVOT, CONTINENT BY ROAST LEVEL
-- Roast level is turned from rows into columns, with the average rating in each cell. A blank means there's no review in that cell.
SELECT
    origin_continent                                                     AS continent,
    ROUND(AVG(rating) FILTER (WHERE roast_level = 'Light'), 2)           AS light,
    ROUND(AVG(rating) FILTER (WHERE roast_level = 'Medium-Light'), 2)    AS medium_light,
    ROUND(AVG(rating) FILTER (WHERE roast_level = 'Medium'), 2)          AS medium,
    ROUND(AVG(rating) FILTER (WHERE roast_level = 'Medium-Dark'), 2)     AS medium_dark,
    ROUND(AVG(rating) FILTER (WHERE roast_level = 'Dark'), 2)            AS dark,
    ROUND(AVG(rating) FILTER (WHERE roast_level = 'Very Dark'), 2)       AS very_dark,
    COUNT(*)                                                             AS reviews
FROM v_review_cube
GROUP BY origin_continent
ORDER BY reviews DESC, origin_continent COLLATE "C";


-- Q08. SOURCING, PRICE AND SCORE BY ORIGIN COUNTRY
-- The single-origin countries with at least 20 reviews, with the best average rating first. The median is beside the mean because a few prices are far above the rest.
SELECT
    origin_country                                                         AS country,
    COUNT(*)                                                               AS reviews,
    ROUND(AVG(rating), 2)                                                  AS avg_rating,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY rating)                    AS median_rating,
    COUNT(price_per_100g)                                                  AS n_priced,
    ROUND(AVG(price_per_100g), 2)                                          AS avg_usd_per_100g,
    ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_per_100g)::NUMERIC, 2) AS median_usd_per_100g
FROM v_review_cube
WHERE origin_type = 'single'
GROUP BY origin_country
HAVING COUNT(*) >= 20
ORDER BY avg_rating DESC, origin_country COLLATE "C";


-- Q09. SOURCING, PRICE AND SCORE BY ROASTER REGION
-- ROLLUP(country, state) on the roaster side gives each country, and each state or province inside it, with at least 50 reviews.
SELECT
    CASE WHEN GROUPING(roaster_country) = 1 THEN '(all)' ELSE roaster_country END AS roaster_country,
    CASE WHEN GROUPING(roaster_state) = 1 THEN '(all)' ELSE roaster_state END     AS roaster_state,
    COUNT(*)                                AS reviews,
    COUNT(DISTINCT roaster_name)            AS roasters,
    ROUND(AVG(rating), 2)                   AS avg_rating,
    COUNT(price_per_100g)                   AS n_priced,
    ROUND(AVG(price_per_100g), 2)           AS avg_usd_per_100g
FROM v_review_cube
GROUP BY ROLLUP (roaster_country, roaster_state)
HAVING COUNT(*) >= 50
ORDER BY GROUPING(roaster_country), roaster_country COLLATE "C", GROUPING(roaster_state) DESC, reviews DESC,
         roaster_state COLLATE "C";


-- Q10. SOURCING, PRICE AND SCORE OVER TIME BY YEAR
-- Prices are in nominal USD, so they aren't adjusted for inflation. share_93_up is the share of reviews scored 93 or more.
SELECT
    year,
    COUNT(*)                                                       AS reviews,
    ROUND(AVG(rating), 2)                                          AS avg_rating,
    ROUND(100.0 * COUNT(*) FILTER (WHERE rating >= 93) / COUNT(*), 1) AS share_93_up,
    COUNT(price_per_100g)                                          AS n_priced,
    ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_per_100g)::NUMERIC, 2) AS median_usd_per_100g
FROM v_review_cube
GROUP BY year
ORDER BY year;


-- Q11. COLOMBIA AGAINST OTHER SINGLE ORIGINS, WITHIN EACH ROAST LEVEL
-- Comparing inside each roast level holds the roast fixed, so a gap isn't just Colombia being roasted lighter or darker.
SELECT
    roast_level,
    COUNT(*) FILTER (WHERE origin_country = 'Colombia')                      AS colombia_reviews,
    ROUND(AVG(rating) FILTER (WHERE origin_country = 'Colombia'), 2)         AS colombia_avg,
    COUNT(*) FILTER (WHERE origin_country <> 'Colombia')                     AS other_reviews,
    ROUND(AVG(rating) FILTER (WHERE origin_country <> 'Colombia'), 2)        AS other_avg,
    ROUND(AVG(rating) FILTER (WHERE origin_country = 'Colombia')
        - AVG(rating) FILTER (WHERE origin_country <> 'Colombia'), 2)        AS gap
FROM v_review_cube
WHERE origin_type = 'single'
GROUP BY roast_level, roast_order
ORDER BY roast_order, roast_level COLLATE "C";


-- Q12. COLOMBIA AGAINST OTHER SINGLE ORIGINS, WITHIN EACH PRICE BAND
-- This is the same comparison but holding the price fixed instead. P1 is the cheapest quarter of the reviews with a USD price, and P4 the most expensive.
SELECT
    price_band,
    COUNT(*) FILTER (WHERE origin_country = 'Colombia')                      AS colombia_reviews,
    ROUND(AVG(rating) FILTER (WHERE origin_country = 'Colombia'), 2)         AS colombia_avg,
    COUNT(*) FILTER (WHERE origin_country <> 'Colombia')                     AS other_reviews,
    ROUND(AVG(rating) FILTER (WHERE origin_country <> 'Colombia'), 2)        AS other_avg,
    ROUND(AVG(rating) FILTER (WHERE origin_country = 'Colombia')
        - AVG(rating) FILTER (WHERE origin_country <> 'Colombia'), 2)        AS gap,
    ROUND(MIN(price_per_100g), 2)                                            AS band_min_usd,
    ROUND(MAX(price_per_100g), 2)                                            AS band_max_usd
FROM v_review_cube
WHERE origin_type = 'single'
GROUP BY price_band
ORDER BY price_band COLLATE "C";


-- Q13. ROASTERS WITH THE BEST-RATED COLOMBIAN COFFEES
-- The roasters with at least three Colombian reviews, with the best average first.
-- A tie in the average goes to the roaster with more Colombian reviews and then by name, so the LIMIT cuts in the same place on every run.
SELECT
    roaster_name,
    roaster_country,
    roaster_state,
    COUNT(*)                                AS colombia_reviews,
    ROUND(AVG(rating), 2)                   AS avg_rating,
    MAX(rating)                             AS best_rating,
    MIN(year) || '-' || MAX(year)           AS years
FROM v_review_cube
WHERE origin_country = 'Colombia'
GROUP BY roaster_name, roaster_country, roaster_state
HAVING COUNT(*) >= 3
ORDER BY avg_rating DESC, colombia_reviews DESC, roaster_name COLLATE "C", roaster_country COLLATE "C",
         roaster_state COLLATE "C"
LIMIT 15;
