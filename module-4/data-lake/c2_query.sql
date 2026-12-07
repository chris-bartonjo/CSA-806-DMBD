WITH d AS (
  SELECT county_code, day, SUM(cases) AS cases
  FROM daily_admissions WHERE diagnosis = 'AWD' GROUP BY ALL
), b AS (
  SELECT county_code, day, cases,
         AVG(cases) OVER w AS base_mean,
         STDDEV_SAMP(cases) OVER w AS base_sd
  FROM d
  WINDOW w AS (PARTITION BY county_code ORDER BY day
               ROWS BETWEEN 9 PRECEDING AND 3 PRECEDING)
)
SELECT county_code, day, cases, base_mean, base_sd
FROM b
WHERE cases >= 5 AND cases > base_mean + 3 * GREATEST(base_sd, SQRT(base_mean), 1)
