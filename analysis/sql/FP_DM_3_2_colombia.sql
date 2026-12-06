-- Name:         Mauricio Gonzalez
-- Class:        CS 7050 Data Warehouse and Mining
-- Term:         Fall 2026
-- Instructor:   Ferosh Jacob
-- Assignment:   Final Project - Colombia sourcing analysis
--
-- How I answer the sourcing questions:
-- Each numbered query is one question that a roaster or an importer would ask about Colombian coffee, answered with one OLAP operation over the warehouse.
-- Colombia means the single-origin Colombian reviews, and they're compared with every other single-origin review, so blends and undisclosed origins stay out of both sides.
-- Since scores climbed from 79.91 in 1997 to 93.28 in 2022, most comparisons with other origins are made inside the same year, to ensure a fair baseline.
-- The price is in USD per 100 g and only exists from 2009 on, for the prices the warehouse could convert. price_band is the warehouse's quartile of that price.
-- colombia_area is the area named just before "Colombia" in the raw origin text (analysis.v_colombia).

SET search_path TO analysis, dw;


-- 1. HOW MANY COLOMBIAN REVIEWS ARE THERE AND HOW DO THEY SCORE
-- This rolls the single origins up to their country, to see Colombia's place among the 20 countries with the most reviews across all years.
SELECT origin_country AS country,
       COUNT(*) AS reviews,
       ROUND(AVG(rating), 2) AS mean_rating,
       ROUND(100.0 * COUNT(*) FILTER (WHERE rating >= 94) / COUNT(*), 1) AS rated_94_plus_pct,
       ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_per_100g)::NUMERIC, 2) AS median_price_per_100g,
       MIN(year) AS first_year,
       MAX(year) AS last_year
FROM v_review
WHERE origin_type = 'single'
GROUP BY origin_country
ORDER BY reviews DESC, country
LIMIT 20;


-- 2. HOW HAS COLOMBIA SCORED OVER TIME AGAINST THE REST
-- This drills down to the year, comparing Colombia's mean with the other single origins reviewed the same year, so that the climb in scores cancels out of the gap.
SELECT year,
       COUNT(*) FILTER (WHERE origin_country = 'Colombia') AS colombia_reviews,
       ROUND(AVG(rating) FILTER (WHERE origin_country = 'Colombia'), 2) AS colombia_mean,
       ROUND(AVG(rating) FILTER (WHERE origin_country <> 'Colombia'), 2) AS other_single_origin_mean,
       ROUND(AVG(rating) FILTER (WHERE origin_country = 'Colombia') - AVG(rating) FILTER (WHERE origin_country <> 'Colombia'), 2) AS gap,
       ROUND((PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_per_100g) FILTER (WHERE origin_country = 'Colombia'))::NUMERIC, 2) AS colombia_median_price,
       ROUND((PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_per_100g) FILTER (WHERE origin_country <> 'Colombia'))::NUMERIC, 2) AS other_median_price
FROM v_review
WHERE origin_type = 'single'
GROUP BY year
ORDER BY year;


-- 3. WHICH COLOMBIAN AREAS SCORE BEST, AND AT WHAT PRICE
-- This drills down from the country to its areas, for the areas with 5 or more reviews. The 2017_on columns only count the reviews from 2017 on.
SELECT colombia_area AS area,
       COUNT(*) AS reviews,
       ROUND(AVG(rating), 2) AS mean_rating_all_years,
       COUNT(*) FILTER (WHERE year >= 2017) AS reviews_2017_on,
       ROUND(AVG(rating) FILTER (WHERE year >= 2017), 2) AS mean_rating_2017_on,
       ROUND(100.0 * COUNT(*) FILTER (WHERE year >= 2017 AND rating >= 94) / NULLIF(COUNT(*) FILTER (WHERE year >= 2017), 0), 1) AS rated_94_plus_2017_on_pct,
       ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_per_100g)::NUMERIC, 2) AS median_price_per_100g,
       MIN(year) AS first_year,
       MAX(year) AS last_year
FROM v_colombia
GROUP BY colombia_area
HAVING COUNT(*) >= 5
ORDER BY reviews DESC, area;


-- 4. WHICH AREAS GIVE A HIGH SCORE FOR THE MONEY
-- This is a dice on area and price band from 2017 on, with each area's reviews and mean rating inside each price quarter.
SELECT colombia_area AS area,
       price_band,
       COUNT(*) AS reviews,
       ROUND(AVG(rating), 2) AS mean_rating,
       ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_per_100g)::NUMERIC, 2) AS median_price_per_100g
FROM v_colombia
WHERE year >= 2017
  AND price_band <> '(no USD price)'
  AND colombia_area IN (SELECT colombia_area FROM v_colombia WHERE year >= 2017 GROUP BY colombia_area HAVING COUNT(*) >= 10)
GROUP BY colombia_area, price_band
ORDER BY area, price_band;


-- 5. DOES PAYING MORE FOR COLOMBIA BUY MORE THAN IT DOES ELSEWHERE
-- This is a dice on origin and price band, comparing Colombia against the other single origins inside each price quarter. They're compared year by year and then averaged, with Colombia's reviews as the weights.
WITH cells AS (
    SELECT price_band, year,
           COUNT(*) FILTER (WHERE origin_country = 'Colombia') AS n_col,
           AVG(rating) FILTER (WHERE origin_country = 'Colombia') AS col_mean,
           AVG(rating) FILTER (WHERE origin_country <> 'Colombia') AS other_mean
    FROM v_review
    WHERE origin_type = 'single' AND price_band <> '(no USD price)'
    GROUP BY price_band, year
)
SELECT price_band,
       SUM(n_col) AS colombia_reviews,
       ROUND(SUM(n_col * col_mean) / SUM(n_col), 2) AS colombia_mean,
       ROUND(SUM(n_col * other_mean) / SUM(n_col), 2) AS other_mean_same_years,
       ROUND(SUM(n_col * (col_mean - other_mean)) / SUM(n_col), 2) AS gap_same_year_and_band
FROM cells
WHERE n_col > 0 AND other_mean IS NOT NULL
GROUP BY price_band
ORDER BY price_band;


-- 6. HOW DOES COLOMBIA SCORE ONCE ROAST LEVEL IS HELD FIXED
-- This is a dice on origin and roast level, with the same year-matched gap inside each roast level.
WITH cells AS (
    SELECT roast_level, roast_order, year,
           COUNT(*) FILTER (WHERE origin_country = 'Colombia') AS n_col,
           AVG(rating) FILTER (WHERE origin_country = 'Colombia') AS col_mean,
           AVG(rating) FILTER (WHERE origin_country <> 'Colombia') AS other_mean
    FROM v_review
    WHERE origin_type = 'single'
    GROUP BY roast_level, roast_order, year
)
SELECT roast_level,
       SUM(n_col) AS colombia_reviews,
       ROUND(SUM(n_col * col_mean) / SUM(n_col), 2) AS colombia_mean,
       ROUND(SUM(n_col * other_mean) / SUM(n_col), 2) AS other_mean_same_years,
       ROUND(SUM(n_col * (col_mean - other_mean)) / SUM(n_col), 2) AS gap_same_year_and_roast
FROM cells
WHERE n_col > 0 AND other_mean IS NOT NULL
GROUP BY roast_level, roast_order
ORDER BY roast_order, roast_level;


-- 7. HOW DOES COLOMBIA SCORE WITH ROAST LEVEL AND PRICE BOTH HELD FIXED
-- This compares Colombia against the other single origins from the exact same year, roast level and price band, averaged with Colombia's reviews as the weights. Only the cells with both sides count.
WITH cells AS (
    SELECT year, roast_level, price_band,
           COUNT(*) FILTER (WHERE origin_country = 'Colombia') AS n_col,
           COUNT(*) FILTER (WHERE origin_country <> 'Colombia') AS n_other,
           AVG(rating) FILTER (WHERE origin_country = 'Colombia') AS col_mean,
           AVG(rating) FILTER (WHERE origin_country <> 'Colombia') AS other_mean
    FROM v_review
    WHERE origin_type = 'single' AND price_band <> '(no USD price)'
    GROUP BY year, roast_level, price_band
)
SELECT COUNT(*) AS matched_cells,
       SUM(n_col) AS colombia_reviews_matched,
       SUM(n_other) AS other_reviews_matched,
       ROUND(SUM(n_col * col_mean) / SUM(n_col), 2) AS colombia_mean,
       ROUND(SUM(n_col * other_mean) / SUM(n_col), 2) AS other_mean_matched,
       ROUND(SUM(n_col * (col_mean - other_mean)) / SUM(n_col), 2) AS gap_year_roast_price_held_fixed,
       ROUND(100.0 * COUNT(*) FILTER (WHERE col_mean > other_mean) / COUNT(*), 1) AS cells_colombia_ahead_pct
FROM cells
WHERE n_col > 0 AND n_other > 0;


-- 8. HAS THE ROAST LEVEL OF COLOMBIAN LOTS CHANGED OVER TIME
-- This is a pivot with roast level as columns, rolled up to three periods, comparing the roast levels of the Colombian reviews with the other single origins.
SELECT CASE WHEN year < 2010 THEN '1997-2009' WHEN year < 2017 THEN '2010-2016' ELSE '2017-2023' END AS period,
       CASE WHEN origin_country = 'Colombia' THEN 'Colombia' ELSE 'other single origins' END AS origin,
       COUNT(*) AS reviews,
       ROUND(100.0 * COUNT(*) FILTER (WHERE roast_level = 'Light') / COUNT(*), 1) AS light_pct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE roast_level = 'Medium-Light') / COUNT(*), 1) AS medium_light_pct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE roast_level = 'Medium') / COUNT(*), 1) AS medium_pct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE roast_level = 'Medium-Dark') / COUNT(*), 1) AS medium_dark_pct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE roast_level IN ('Dark', 'Very Dark')) / COUNT(*), 1) AS dark_or_very_dark_pct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE roast_level = '(not stated)') / COUNT(*), 1) AS not_stated_pct,
       ROUND(AVG(agtron_ground), 1) AS mean_agtron_ground
FROM v_review
WHERE origin_type = 'single'
GROUP BY 1, 2
ORDER BY 1, 2;


-- 9. WHICH ROASTERS HAVE THE BEST-RATED COLOMBIAN COFFEES
-- This rolls the Colombian reviews up to their roaster, for the roasters with 4 or more. own_other_mean is the same roaster's other single origins in the same years, so that a roaster that scores well on everything doesn't look like a Colombia specialist.
WITH col AS (
    SELECT roaster_name, roaster_country, COUNT(*) AS n, AVG(rating) AS mean_rating,
           MIN(year) AS first_year, MAX(year) AS last_year,
           STRING_AGG(DISTINCT colombia_area, ', ' ORDER BY colombia_area) AS areas
    FROM v_colombia
    GROUP BY roaster_name, roaster_country
    HAVING COUNT(*) >= 4
),
other AS (
    SELECT v.roaster_name, AVG(v.rating) AS mean_rating, COUNT(*) AS n
    FROM v_review v
    JOIN col c ON c.roaster_name = v.roaster_name
    WHERE v.origin_type = 'single' AND v.origin_country <> 'Colombia' AND v.year BETWEEN c.first_year AND c.last_year
    GROUP BY v.roaster_name
)
SELECT c.roaster_name, c.roaster_country,
       c.n AS colombian_reviews,
       ROUND(c.mean_rating, 2) AS colombian_mean,
       COALESCE(o.n, 0) AS own_other_reviews,
       ROUND(o.mean_rating, 2) AS own_other_mean,
       ROUND(c.mean_rating - o.mean_rating, 2) AS colombia_minus_own_other,
       c.first_year || '-' || c.last_year AS years,
       c.areas
FROM col c
LEFT JOIN other o ON o.roaster_name = c.roaster_name
ORDER BY colombian_mean DESC, colombian_reviews DESC, c.roaster_name, c.roaster_country;


-- 10. WHERE ARE THE ROASTERS THAT SEND COLOMBIAN LOTS IN
-- This rolls up the roaster side with GROUP BY ROLLUP from 2017 on, with every country's total first, then its states and then the grand total, to see who sources Colombian coffee and how it scores.
SELECT CASE WHEN GROUPING(roaster_country) = 1 THEN '(all countries)' ELSE roaster_country END AS roaster_country,
       CASE WHEN GROUPING(roaster_state) = 1 THEN '(all states)' ELSE roaster_state END AS roaster_state,
       COUNT(*) AS colombian_reviews,
       COUNT(DISTINCT roaster_name) AS roasters,
       ROUND(AVG(rating), 2) AS mean_rating,
       ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_per_100g)::NUMERIC, 2) AS median_price_per_100g
FROM v_colombia
WHERE year >= 2017
GROUP BY ROLLUP (roaster_country, roaster_state)
HAVING COUNT(*) >= 5
ORDER BY GROUPING(roaster_country), 1, GROUPING(roaster_state) DESC, colombian_reviews DESC, 2;


-- 11. WHAT ARE THE BEST RECENT COLOMBIAN LOTS
-- This slices the data to Colombia from 2020 on, rated 94 or more, which gives a sourcing shortlist with the area, roaster, roast level and price.
SELECT year_month, rating, colombia_area AS area, roaster_name, roaster_country, roast_level,
       ROUND(price_per_100g, 2) AS price_per_100g,
       coffee_origin_raw AS origin_as_written,
       url
FROM v_colombia
WHERE year >= 2020 AND rating >= 94
ORDER BY rating DESC, year_month DESC, url;
