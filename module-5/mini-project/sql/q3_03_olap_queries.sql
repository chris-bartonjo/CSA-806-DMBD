-- Question 3: OLAP queries on the store sales warehouse. Each query starts with a "-- name:" line so the notebook
-- can run them one by one. The measure is units sold (the data has no prices, so there are no money values).

---------------------------------------------------------------------------------------------------------------
-- 1. SLICE on one product category: SCHOOL AND OFFICE SUPPLIES.
-- This family was only recorded from July 2015, so the slice starts there.
---------------------------------------------------------------------------------------------------------------

-- name: slice_month_region
-- The slice by month and region of Ecuador.
SELECT year_month,
       round(sum(units_sold) FILTER (WHERE region = 'Coast'))     AS coast,
       round(sum(units_sold) FILTER (WHERE region = 'Highlands')) AS highlands,
       round(sum(units_sold) FILTER (WHERE region = 'Amazon'))    AS amazon,
       round(sum(units_sold))                                     AS all_regions
FROM v_sales
WHERE family = 'SCHOOL AND OFFICE SUPPLIES' AND date_value >= DATE '2015-07-01'
GROUP BY year_month
ORDER BY year_month;

-- name: slice_peak_month_state
-- For each province: the calendar month with the most school supplies sold and that month's share of the year.
WITH m AS (
    SELECT state, region, month, month_name, sum(units_sold) AS units
    FROM v_sales
    WHERE family = 'SCHOOL AND OFFICE SUPPLIES' AND date_value >= DATE '2015-07-01'
    GROUP BY state, region, month, month_name
)
SELECT DISTINCT ON (state) state, region, month_name AS peak_month, round(units) AS peak_units,
       round(100 * units / sum(units) OVER (PARTITION BY state), 1) AS peak_share_pct,
       round(sum(units) OVER (PARTITION BY state)) AS state_units
FROM m
ORDER BY state, units DESC;

-- name: slice_share
-- How large the slice is: school supplies against all families, from July 2015.
SELECT round(sum(units_sold) FILTER (WHERE family = 'SCHOOL AND OFFICE SUPPLIES')) AS school_units,
       round(sum(units_sold)) AS all_units,
       round(100 * sum(units_sold) FILTER (WHERE family = 'SCHOOL AND OFFICE SUPPLIES') / sum(units_sold), 3) AS share_pct
FROM v_sales
WHERE date_value >= DATE '2015-07-01';

---------------------------------------------------------------------------------------------------------------
-- 2. DRILL-DOWN for one store: store 44 in Quito, the store with the most units sold.
-- Level 1 is the monthly summary for 2016, level 2 the days of a month, level 3 the families on one day.
---------------------------------------------------------------------------------------------------------------

-- name: store_ranking
SELECT store_nbr, city, store_type, round(sum(units_sold)) AS units
FROM v_sales
GROUP BY store_nbr, city, store_type
ORDER BY units DESC
LIMIT 5;

-- name: drill_month
SELECT year_month, month_name, round(sum(units_sold)) AS units,
       count(DISTINCT date_value) FILTER (WHERE units_sold > 0) AS days_open,
       round(sum(units_sold) / count(DISTINCT date_value) FILTER (WHERE units_sold > 0)) AS units_per_day,
       sum(items_on_promotion) AS items_on_promotion
FROM v_sales
WHERE store_nbr = 44 AND year = 2016
GROUP BY year_month, month_name
ORDER BY year_month;

-- name: drill_day_april
SELECT date_value, day_of_week, iso_dow, round(sum(units_sold)) AS units, national_event
FROM v_sales
WHERE store_nbr = 44 AND year_month = '2016-04'
GROUP BY date_value, day_of_week, iso_dow, national_event
ORDER BY date_value;

-- name: drill_day_december
SELECT date_value, day_of_week, iso_dow, round(sum(units_sold)) AS units, national_event
FROM v_sales
WHERE store_nbr = 44 AND year_month = '2016-12'
GROUP BY date_value, day_of_week, iso_dow, national_event
ORDER BY date_value;

-- name: drill_family_quake_day
-- Level 3: the families on Sunday 17 April 2016, the day after the earthquake, against the other April Sundays.
WITH f AS (
    SELECT department, family,
           sum(units_sold) FILTER (WHERE date_value = DATE '2016-04-17') AS units_17_april,
           sum(units_sold) FILTER (WHERE date_value IN (DATE '2016-04-03', DATE '2016-04-10', DATE '2016-04-24')) / 3
               AS avg_other_sundays
    FROM v_sales
    WHERE store_nbr = 44 AND date_value IN (DATE '2016-04-03', DATE '2016-04-10', DATE '2016-04-17', DATE '2016-04-24')
    GROUP BY department, family
)
SELECT department, family, round(units_17_april) AS units_17_april, round(avg_other_sundays) AS avg_other_sundays
FROM f
ORDER BY units_17_april - avg_other_sundays DESC;

---------------------------------------------------------------------------------------------------------------
-- 3. ROLL-UP from days to quarters to years.
---------------------------------------------------------------------------------------------------------------

-- name: rollup_quarter
-- ROLLUP gives each quarter, a subtotal for each year and a grand total in one query.
-- gap_family_days counts days on which a family sold nothing in the whole chain (1 January excluded, when stores
-- are nearly all closed). A high count means the family was not being recorded, not that nothing was sold.
WITH fam_day AS (
    SELECT date_value, quarter_label, family, sum(units_sold) AS units
    FROM v_sales
    GROUP BY date_value, quarter_label, family
), gaps AS (
    SELECT quarter_label,
           count(*) FILTER (WHERE units = 0 AND NOT (extract(month FROM date_value) = 1 AND extract(day FROM date_value) = 1))
               AS gap_family_days
    FROM fam_day
    GROUP BY quarter_label
), q AS (
    SELECT year, quarter, quarter_label, sum(units_sold) AS units, count(DISTINCT date_value) AS days,
           count(DISTINCT store_nbr) FILTER (WHERE units_sold > 0) AS stores
    FROM v_sales
    GROUP BY ROLLUP (year, (quarter, quarter_label))
)
SELECT q.year, q.quarter, q.quarter_label, round(q.units) AS units, q.days, q.stores,
       round(q.units / q.days) AS units_per_day, g.gap_family_days
FROM q
LEFT JOIN gaps g USING (quarter_label)
ORDER BY q.year NULLS LAST, q.quarter NULLS LAST;

-- name: rollup_quarter_like_for_like
-- A fair quarter-by-quarter comparison: only quarters from 2015-Q3 (when all families except books were recorded)
-- and only the 50 stores that were already selling before July 2015. Growth is measured on units per day
-- because 2017-Q3 stops on 15 August.
WITH stores_open AS (
    SELECT store_nbr FROM v_sales WHERE units_sold > 0 GROUP BY store_nbr HAVING min(date_value) < DATE '2015-07-01'
), q AS (
    SELECT year, quarter, quarter_label, sum(units_sold) AS units, count(DISTINCT date_value) AS days
    FROM v_sales
    WHERE date_value >= DATE '2015-07-01' AND store_nbr IN (SELECT store_nbr FROM stores_open)
    GROUP BY year, quarter, quarter_label
)
SELECT quarter_label, round(units) AS units, days, round(units / days) AS units_per_day,
       round(100 * ((units / days) / lag(units / days) OVER (ORDER BY year, quarter) - 1), 1) AS change_vs_last_quarter_pct,
       round(100 * ((units / days) / lag(units / days, 4) OVER (ORDER BY year, quarter) - 1), 1) AS change_vs_same_quarter_last_year_pct,
       (SELECT count(*) FROM stores_open) AS stores
FROM q
ORDER BY year, quarter;

-- name: rollup_quarter_department
-- The like-for-like quarters split by department, to see which departments drive the changes.
WITH stores_open AS (
    SELECT store_nbr FROM v_sales WHERE units_sold > 0 GROUP BY store_nbr HAVING min(date_value) < DATE '2015-07-01'
)
SELECT quarter_label, department, round(sum(units_sold) / count(DISTINCT date_value)) AS units_per_day
FROM v_sales
WHERE date_value >= DATE '2015-07-01' AND store_nbr IN (SELECT store_nbr FROM stores_open)
GROUP BY quarter_label, department
ORDER BY quarter_label, department;
