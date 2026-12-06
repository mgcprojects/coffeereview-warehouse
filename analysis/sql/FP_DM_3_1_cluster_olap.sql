-- Name:         Mauricio Gonzalez
-- Class:        CS 7050 Data Warehouse and Mining
-- Term:         Fall 2026
-- Instructor:   Ferosh Jacob
-- Assignment:   Final Project - OLAP over the clusters
--
-- How I read the clusters with OLAP:
-- The cluster of a review is one more dimension, which comes from analysis.review_cluster.
-- The main run is scores_roast_price with bisecting K-means at the k it chose, and scores_only is the check run.
-- The clusters are numbered by their mean rating from highest to lowest, so cluster 1 is always the highest-rated one.
-- Each query rolls up or drills down the origin hierarchy (continent to country) or the roaster hierarchy (country to state).
-- A share is the percent of that row's reviews that fall in each cluster, so a row can be compared against the overall mix in query 1.

SET search_path TO analysis, dw;


-- 1. CLUSTER PROFILE
-- This rolls the main run up to one row per cluster, with its size, its mean rating and the mean of every feature in the original units.
SELECT rc.cluster_rank AS cluster,
       COUNT(*) AS reviews,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS share_pct,
       ROUND(AVG(v.rating), 2) AS mean_rating,
       ROUND(AVG(v.aroma), 2) AS aroma,
       ROUND(AVG(v.acidity_structure), 2) AS acidity,
       ROUND(AVG(v.body), 2) AS body,
       ROUND(AVG(v.flavor), 2) AS flavor,
       ROUND(AVG(v.aftertaste), 2) AS aftertaste,
       ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY v.price_per_100g)::NUMERIC, 2) AS median_price_per_100g,
       ROUND(AVG(v.agtron_bean), 1) AS agtron_bean,
       ROUND(AVG(v.agtron_ground), 1) AS agtron_ground
FROM review_cluster rc
JOIN v_review v ON v.url = rc.url
WHERE rc.feature_set = 'scores_roast_price' AND rc.method = 'bisecting'
GROUP BY rc.cluster_rank
ORDER BY cluster;


-- 2. CLUSTERS BY ORIGIN CONTINENT
-- This rolls the origin up to its continent, with the share of each continent's clustered reviews in each cluster.
SELECT v.origin_continent AS continent,
       rc.cluster_rank AS cluster,
       COUNT(*) AS reviews,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY v.origin_continent), 1) AS share_of_continent_pct,
       ROUND(AVG(v.rating), 2) AS mean_rating
FROM review_cluster rc
JOIN v_review v ON v.url = rc.url
WHERE rc.feature_set = 'scores_roast_price' AND rc.method = 'bisecting'
GROUP BY v.origin_continent, rc.cluster_rank
ORDER BY continent, cluster;


-- 3. DRILL DOWN TO ORIGIN COUNTRY
-- This drills down from continent to country, for the single origins with 20 or more clustered reviews. top_cluster_lift is the country's share in the highest-rated cluster (cluster 1) divided by that cluster's share overall, so above 1 means that the country lands there more often than the average review.
WITH clustered AS (
    SELECT rc.cluster_rank, v.*
    FROM review_cluster rc
    JOIN v_review v ON v.url = rc.url
    WHERE rc.feature_set = 'scores_roast_price' AND rc.method = 'bisecting'
),
top_cluster AS (
    SELECT cluster_rank, COUNT(*)::NUMERIC / (SELECT COUNT(*) FROM clustered) AS overall_share
    FROM clustered WHERE cluster_rank = 1 GROUP BY cluster_rank
),
by_country AS (
    SELECT origin_continent, origin_country, cluster_rank, COUNT(*) AS n
    FROM clustered
    WHERE origin_type = 'single'
    GROUP BY origin_continent, origin_country, cluster_rank
)
SELECT b.origin_continent AS continent,
       b.origin_country AS country,
       SUM(b.n) AS reviews,
       STRING_AGG(b.cluster_rank || ' ' || ROUND(100.0 * b.n / t.total, 0) || '%', ', ' ORDER BY b.cluster_rank) AS cluster_mix,
       (SELECT cluster_rank FROM top_cluster) AS top_cluster,
       ROUND(100.0 * COALESCE(SUM(b.n) FILTER (WHERE b.cluster_rank = (SELECT cluster_rank FROM top_cluster)), 0) / t.total, 1) AS in_top_cluster_pct,
       ROUND(COALESCE(SUM(b.n) FILTER (WHERE b.cluster_rank = (SELECT cluster_rank FROM top_cluster)), 0)::NUMERIC / t.total
             / (SELECT overall_share FROM top_cluster), 2) AS top_cluster_lift
FROM by_country b
JOIN (SELECT origin_country, SUM(n) AS total FROM by_country GROUP BY origin_country) t USING (origin_country)
GROUP BY b.origin_continent, b.origin_country, t.total
HAVING SUM(b.n) >= 20
ORDER BY top_cluster_lift DESC, reviews DESC, country;


-- 4. CLUSTERS BY ROASTER COUNTRY
-- This rolls the roaster side up to its country, for the roaster countries with 20 or more clustered reviews.
WITH clustered AS (
    SELECT rc.cluster_rank, v.*
    FROM review_cluster rc
    JOIN v_review v ON v.url = rc.url
    WHERE rc.feature_set = 'scores_roast_price' AND rc.method = 'bisecting'
),
by_country AS (
    SELECT roaster_country, cluster_rank, COUNT(*) AS n, AVG(rating) AS mean_rating
    FROM clustered GROUP BY roaster_country, cluster_rank
)
SELECT b.roaster_country,
       SUM(b.n) AS reviews,
       ROUND(SUM(b.n * b.mean_rating) / SUM(b.n), 2) AS mean_rating,
       STRING_AGG(b.cluster_rank || ' ' || ROUND(100.0 * b.n / t.total, 0) || '%', ', ' ORDER BY b.cluster_rank) AS cluster_mix
FROM by_country b
JOIN (SELECT roaster_country, SUM(n) AS total FROM by_country GROUP BY roaster_country) t USING (roaster_country)
GROUP BY b.roaster_country, t.total
HAVING SUM(b.n) >= 20
ORDER BY reviews DESC, b.roaster_country;


-- 5. DRILL DOWN TO ROASTER STATE
-- This drills down from the roaster's country to its state, for the states in the US and Canada with 20 or more clustered reviews.
WITH clustered AS (
    SELECT rc.cluster_rank, v.*
    FROM review_cluster rc
    JOIN v_review v ON v.url = rc.url
    WHERE rc.feature_set = 'scores_roast_price' AND rc.method = 'bisecting'
      AND v.roaster_country IN ('United States', 'Canada')
),
by_state AS (
    SELECT roaster_country, roaster_state, cluster_rank, COUNT(*) AS n, AVG(rating) AS mean_rating
    FROM clustered GROUP BY roaster_country, roaster_state, cluster_rank
)
SELECT b.roaster_country, b.roaster_state,
       SUM(b.n) AS reviews,
       ROUND(SUM(b.n * b.mean_rating) / SUM(b.n), 2) AS mean_rating,
       STRING_AGG(b.cluster_rank || ' ' || ROUND(100.0 * b.n / t.total, 0) || '%', ', ' ORDER BY b.cluster_rank) AS cluster_mix
FROM by_state b
JOIN (SELECT roaster_country, roaster_state, SUM(n) AS total FROM by_state GROUP BY roaster_country, roaster_state) t
  USING (roaster_country, roaster_state)
GROUP BY b.roaster_country, b.roaster_state, t.total
HAVING SUM(b.n) >= 20
ORDER BY reviews DESC, b.roaster_country, b.roaster_state;


-- 6. PIVOT CLUSTER BY ROAST LEVEL, MAIN RUN
-- This is a pivot with roast level as columns, giving the share of each cluster's reviews at each roast level, to see whether the clusters follow it.
SELECT rc.cluster_rank AS cluster,
       COUNT(*) AS reviews,
       ROUND(100.0 * COUNT(*) FILTER (WHERE v.roast_level = 'Light') / COUNT(*), 1) AS light_pct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE v.roast_level = 'Medium-Light') / COUNT(*), 1) AS medium_light_pct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE v.roast_level = 'Medium') / COUNT(*), 1) AS medium_pct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE v.roast_level IN ('Medium-Dark', 'Dark', 'Very Dark')) / COUNT(*), 1) AS medium_dark_or_darker_pct,
       ROUND(AVG(v.agtron_ground), 1) AS mean_agtron_ground
FROM review_cluster rc
JOIN v_review v ON v.url = rc.url
WHERE rc.feature_set = 'scores_roast_price' AND rc.method = 'bisecting'
GROUP BY rc.cluster_rank
ORDER BY mean_agtron_ground, cluster;


-- 7. PIVOT CLUSTER BY ROAST LEVEL, SCORES ONLY
-- This is the same pivot for the check run, where neither Agtron reading is a feature, so only the tasting scores could make the clusters follow roast level.
SELECT rc.cluster_rank AS cluster,
       COUNT(*) AS reviews,
       ROUND(AVG(v.rating), 2) AS mean_rating,
       ROUND(100.0 * COUNT(*) FILTER (WHERE v.roast_level = 'Light') / COUNT(*), 1) AS light_pct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE v.roast_level = 'Medium-Light') / COUNT(*), 1) AS medium_light_pct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE v.roast_level = 'Medium') / COUNT(*), 1) AS medium_pct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE v.roast_level IN ('Medium-Dark', 'Dark', 'Very Dark')) / COUNT(*), 1) AS medium_dark_or_darker_pct,
       ROUND(AVG(v.agtron_ground), 1) AS mean_agtron_ground
FROM review_cluster rc
JOIN v_review v ON v.url = rc.url
WHERE rc.feature_set = 'scores_only' AND rc.method = 'bisecting'
GROUP BY rc.cluster_rank
ORDER BY mean_agtron_ground, cluster;


-- 8. SLICE ON THE HIGHEST-RATED CLUSTER
-- This slices the main run to its highest-rated cluster, cluster 1, and rolls it up to the roasters with 5 or more reviews in it.
WITH clustered AS (
    SELECT rc.cluster_rank, v.*
    FROM review_cluster rc
    JOIN v_review v ON v.url = rc.url
    WHERE rc.feature_set = 'scores_roast_price' AND rc.method = 'bisecting'
),
top_cluster AS (
    SELECT 1 AS cluster_rank
)
SELECT c.cluster_rank AS cluster,
       c.roaster_name, c.roaster_country,
       COUNT(*) AS reviews_in_cluster,
       ROUND(AVG(c.rating), 2) AS mean_rating,
       STRING_AGG(DISTINCT c.origin_country, ', ' ORDER BY c.origin_country) AS origins
FROM clustered c
WHERE c.cluster_rank = (SELECT cluster_rank FROM top_cluster)
GROUP BY c.cluster_rank, c.roaster_name, c.roaster_country
HAVING COUNT(*) >= 5
ORDER BY reviews_in_cluster DESC, mean_rating DESC, c.roaster_name, c.roaster_country;


-- 9. CLUSTERS BY REVIEW YEAR
-- This drills the main run down by year. Since scores climb with the years, it checks whether the clusters are just years in disguise, because then one cluster would fill the early years and another the late ones.
WITH by_year AS (
    SELECT v.year, rc.cluster_rank, COUNT(*) AS n, SUM(v.rating) AS rating_sum
    FROM review_cluster rc
    JOIN v_review v ON v.url = rc.url
    WHERE rc.feature_set = 'scores_roast_price' AND rc.method = 'bisecting'
    GROUP BY v.year, rc.cluster_rank
),
shares AS (
    SELECT b.*, ROUND(100.0 * n / SUM(n) OVER (PARTITION BY year), 0) AS pct FROM by_year b
)
SELECT year,
       SUM(n) AS reviews,
       ROUND(SUM(rating_sum) / SUM(n), 2) AS mean_rating,
       STRING_AGG(cluster_rank || ' ' || pct || '%', ', ' ORDER BY cluster_rank) AS cluster_mix
FROM shares
GROUP BY year
ORDER BY year;
