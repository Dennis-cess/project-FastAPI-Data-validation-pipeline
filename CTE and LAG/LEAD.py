import pandas as pd

query = """
WITH base AS (
    SELECT iso3, year, value
    FROM observations
    WHERE indicator = 'NY.GDP.PCAP.CD'
),
lagged AS (
    SELECT
        iso3, year, value,
        LAG(value)  OVER w AS prev_value,
        LAG(year)   OVER w AS prev_year,
        LEAD(value) OVER w AS next_value,
        AVG(value)  OVER (
            PARTITION BY iso3 ORDER BY year
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS ma_3yr
    FROM base
    WINDOW w AS (PARTITION BY iso3 ORDER BY year)
)
SELECT
    iso3, year, value,
    ROUND((value - prev_value) * 100.0 / prev_value, 2)      AS yoy_growth_pct,
    ROUND((next_value - value) * 100.0 / value, 2)           AS next_yr_growth_pct,  -- target variable
    ROUND(ma_3yr, 2)                                         AS ma_3yr,
    CASE WHEN year - prev_year = 1 THEN 1 ELSE 0 END         AS is_consecutive
FROM lagged
ORDER BY iso3, year
"""

features = pd.read_sql(query, conn)
print(features.head(10))