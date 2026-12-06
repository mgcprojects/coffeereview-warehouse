-- Name:         Mauricio Gonzalez
-- Class:        CS 7050 Data Warehouse and Mining
-- Term:         Fall 2026
-- Instructor:   Ferosh Jacob
-- Assignment:   Final Project - text against score divergence
--
-- How I measure the divergence:
-- The divergence is the predicted rating minus the published one, where the prediction comes from a model that only read the text of the review.
-- Above 0 means that the text reads warmer than the grade, and below 0 means that the grade is higher than the text suggests.
-- Every query groups by arm, so Naive Bayes and each of the three language-model arms get their own rows.
-- Only the test split counts, so that no model is judged on reviews it was trained or tuned on.
-- Because text models mostly pull their guesses toward the average, low published scores get a positive divergence and high ones a negative one, no matter the origin.
-- excess_divergence adjusts this by taking a review's divergence minus the average divergence of the test reviews with the same published rating, in the same arm.

SET search_path TO analysis, dw;


-- 1. EVERY ARM AT A GLANCE
-- This rolls the test split up to one row per arm.
SELECT p.arm,
       COUNT(*) AS test_reviews,
       ROUND(AVG(p.predicted_rating - v.rating), 2) AS mean_divergence,
       ROUND(AVG(ABS(p.predicted_rating - v.rating)), 2) AS mean_absolute_divergence,
       ROUND(100.0 * COUNT(*) FILTER (WHERE p.predicted_rating - v.rating >= 3) / COUNT(*), 1) AS text_warmer_by_3_plus_pct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE p.predicted_rating - v.rating <= -3) / COUNT(*), 1) AS grade_higher_by_3_plus_pct,
       COUNT(DISTINCT p.predicted_rating) AS distinct_predictions
FROM prediction p
JOIN v_review v ON v.url = p.url
WHERE p.split = 'test'
GROUP BY p.arm
ORDER BY p.arm;


-- 2. DIVERGENCE BY PUBLISHED RATING
-- This drills down on the rating itself, with the mean divergence at each published rating band, which is the pull toward the average that excess_divergence takes out.
SELECT p.arm,
       CASE WHEN v.rating < 85 THEN '1. below 85' WHEN v.rating < 90 THEN '2. 85-89' WHEN v.rating < 93 THEN '3. 90-92'
            WHEN v.rating < 95 THEN '4. 93-94' ELSE '5. 95 and up' END AS published_rating,
       COUNT(*) AS test_reviews,
       ROUND(AVG(v.rating), 2) AS mean_published,
       ROUND(AVG(p.predicted_rating), 2) AS mean_predicted,
       ROUND(AVG(p.predicted_rating - v.rating), 2) AS mean_divergence
FROM prediction p
JOIN v_review v ON v.url = p.url
WHERE p.split = 'test'
GROUP BY p.arm, 2
ORDER BY p.arm, 2;


-- 3. DIVERGENCE BY ORIGIN CONTINENT
-- This rolls the single origins up to their continent.
WITH scored AS (
    SELECT p.arm, v.*, p.predicted_rating - v.rating AS divergence,
           p.predicted_rating - v.rating - AVG(p.predicted_rating - v.rating) OVER (PARTITION BY p.arm, v.rating) AS excess
    FROM prediction p
    JOIN v_review v ON v.url = p.url
    WHERE p.split = 'test'
)
SELECT arm, origin_continent AS continent,
       COUNT(*) AS test_reviews,
       ROUND(AVG(rating), 2) AS mean_published,
       ROUND(AVG(divergence), 2) AS mean_divergence,
       ROUND(AVG(excess), 2) AS excess_divergence
FROM scored
WHERE origin_type = 'single'
GROUP BY arm, origin_continent
ORDER BY arm, excess_divergence DESC, continent;


-- 4. DIVERGENCE BY ORIGIN COUNTRY
-- This drills down from continent to country, for the countries with 15 or more test reviews. A positive excess means that reviewers write about that origin more warmly than they grade it.
WITH scored AS (
    SELECT p.arm, v.*, p.predicted_rating - v.rating AS divergence,
           p.predicted_rating - v.rating - AVG(p.predicted_rating - v.rating) OVER (PARTITION BY p.arm, v.rating) AS excess
    FROM prediction p
    JOIN v_review v ON v.url = p.url
    WHERE p.split = 'test'
)
SELECT arm, origin_continent AS continent, origin_country AS country,
       COUNT(*) AS test_reviews,
       ROUND(AVG(rating), 2) AS mean_published,
       ROUND(AVG(divergence), 2) AS mean_divergence,
       ROUND(AVG(excess), 2) AS excess_divergence,
       ROUND(AVG(ABS(divergence)), 2) AS mean_absolute_divergence
FROM scored
WHERE origin_type = 'single'
GROUP BY arm, origin_continent, origin_country
HAVING COUNT(*) >= 15
ORDER BY arm, excess_divergence DESC, country;


-- 5. DIVERGENCE BY ROASTER
-- This rolls up to the roaster, for the roasters with 8 or more test reviews.
WITH scored AS (
    SELECT p.arm, v.*, p.predicted_rating - v.rating AS divergence,
           p.predicted_rating - v.rating - AVG(p.predicted_rating - v.rating) OVER (PARTITION BY p.arm, v.rating) AS excess
    FROM prediction p
    JOIN v_review v ON v.url = p.url
    WHERE p.split = 'test'
)
SELECT arm, roaster_name, roaster_country,
       COUNT(*) AS test_reviews,
       ROUND(AVG(rating), 2) AS mean_published,
       ROUND(AVG(divergence), 2) AS mean_divergence,
       ROUND(AVG(excess), 2) AS excess_divergence
FROM scored
GROUP BY arm, roaster_name, roaster_country
HAVING COUNT(*) >= 8
ORDER BY arm, excess_divergence DESC, roaster_name, roaster_country;


-- 6. DIVERGENCE BY ROASTER REGION
-- This rolls up the roaster side with GROUP BY ROLLUP, with the country totals and then the US and Canadian states with 15 or more test reviews.
WITH scored AS (
    SELECT p.arm, v.*, p.predicted_rating - v.rating AS divergence,
           p.predicted_rating - v.rating - AVG(p.predicted_rating - v.rating) OVER (PARTITION BY p.arm, v.rating) AS excess
    FROM prediction p
    JOIN v_review v ON v.url = p.url
    WHERE p.split = 'test'
)
SELECT arm,
       CASE WHEN GROUPING(roaster_country) = 1 THEN '(all countries)' ELSE roaster_country END AS roaster_country,
       CASE WHEN GROUPING(roaster_state) = 1 THEN '(all states)' ELSE roaster_state END AS roaster_state,
       COUNT(*) AS test_reviews,
       ROUND(AVG(rating), 2) AS mean_published,
       ROUND(AVG(divergence), 2) AS mean_divergence,
       ROUND(AVG(excess), 2) AS excess_divergence
FROM scored
GROUP BY arm, ROLLUP (roaster_country, roaster_state)
HAVING COUNT(*) >= 15
ORDER BY arm, GROUPING(roaster_country), 2, GROUPING(roaster_state) DESC, test_reviews DESC, 3;


-- 7. DIVERGENCE BY ROAST LEVEL
-- This breaks the divergence down by roast level.
WITH scored AS (
    SELECT p.arm, v.*, p.predicted_rating - v.rating AS divergence,
           p.predicted_rating - v.rating - AVG(p.predicted_rating - v.rating) OVER (PARTITION BY p.arm, v.rating) AS excess
    FROM prediction p
    JOIN v_review v ON v.url = p.url
    WHERE p.split = 'test'
)
SELECT arm, roast_level,
       COUNT(*) AS test_reviews,
       ROUND(AVG(rating), 2) AS mean_published,
       ROUND(AVG(divergence), 2) AS mean_divergence,
       ROUND(AVG(excess), 2) AS excess_divergence,
       ROUND(AVG(ABS(divergence)), 2) AS mean_absolute_divergence
FROM scored
GROUP BY arm, roast_level, roast_order
ORDER BY arm, roast_order, roast_level;


-- 8. DIVERGENCE FOR COLOMBIA
-- This slices to Colombia on every split, since the test split alone has too few Colombian reviews to drill down into areas. The training reviews are in-sample for the model, so this table is labeled all splits and isn't compared with the test-only tables above.
WITH scored AS (
    SELECT p.arm, p.split, c.*, p.predicted_rating - c.rating AS divergence
    FROM prediction p
    JOIN v_colombia c ON c.url = p.url
)
SELECT arm,
       CASE WHEN GROUPING(colombia_area) = 1 THEN '(all of Colombia)' ELSE colombia_area END AS area,
       COUNT(*) AS reviews_all_splits,
       COUNT(*) FILTER (WHERE split = 'test') AS test_reviews,
       ROUND(AVG(rating), 2) AS mean_published,
       ROUND(AVG(divergence), 2) AS mean_divergence_all_splits,
       ROUND(AVG(divergence) FILTER (WHERE split = 'test'), 2) AS mean_divergence_test
FROM scored
GROUP BY arm, ROLLUP (colombia_area)
HAVING COUNT(*) >= 10
ORDER BY arm, GROUPING(colombia_area) DESC, reviews_all_splits DESC, area;


-- 9. THE BIGGEST DIVERGENCES
-- This slices to the test reviews where the text and the grade disagree by 5 points or more in either direction, with the 15 biggest for each arm.
SELECT arm, divergence, published, predicted, origin_country, roaster_name, roast_level, year, url
FROM (
    SELECT p.arm,
           ROUND(p.predicted_rating - v.rating, 1) AS divergence,
           v.rating AS published,
           ROUND(p.predicted_rating, 1) AS predicted,
           v.origin_country, v.roaster_name, v.roast_level, v.year, v.url,
           ROW_NUMBER() OVER (PARTITION BY p.arm ORDER BY ABS(p.predicted_rating - v.rating) DESC, v.url) AS rank_in_arm
    FROM prediction p
    JOIN v_review v ON v.url = p.url
    WHERE p.split = 'test' AND ABS(p.predicted_rating - v.rating) >= 5
) ranked
WHERE rank_in_arm <= 15
ORDER BY arm, rank_in_arm;
