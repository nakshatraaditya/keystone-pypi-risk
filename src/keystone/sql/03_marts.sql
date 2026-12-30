-- Mart layer: analysis-ready tables (also the source of the Power BI model).

CREATE OR REPLACE TABLE mart_package_activity AS
WITH r AS (
    SELECT
        package,
        MIN(release_time)                                         AS first_release,
        MAX(release_time)                                         AS last_release,
        COUNT(*)                                                  AS n_releases,
        COUNT(*) FILTER (WHERE NOT is_prerelease)                 AS n_stable_releases,
        COUNT(*) FILTER (WHERE release_time >= TIMESTAMPTZ '{cutoff}' - INTERVAL 365 DAY) AS releases_last_365d,
        MEDIAN(date_diff('day', prev_release_time, release_time)) AS median_gap_days,
        MAX(n_platform_wheels)                                    AS max_platform_wheels
    FROM int_releases
    GROUP BY package
)
SELECT
    p.*,
    r.first_release, r.last_release, r.n_releases, r.n_stable_releases,
    r.releases_last_365d, r.median_gap_days, r.max_platform_wheels,
    date_diff('day', r.last_release, TIMESTAMPTZ '{cutoff}')  AS days_since_release,
    date_diff('day', r.first_release, TIMESTAMPTZ '{cutoff}') AS age_days,
    r.max_platform_wheels > 0                                 AS has_compiled_code,
    CASE
        WHEN date_diff('day', r.last_release, TIMESTAMPTZ '{cutoff}') <= 365  THEN 'Active'
        WHEN date_diff('day', r.last_release, TIMESTAMPTZ '{cutoff}') <= 730  THEN 'Slowing'
        WHEN date_diff('day', r.last_release, TIMESTAMPTZ '{cutoff}') <= 1460 THEN 'Dormant'
        ELSE 'Abandoned?'
    END                                                       AS activity_band
FROM stg_packages p
LEFT JOIN r USING (package);

CREATE OR REPLACE TABLE mart_releases_by_month AS
SELECT
    package,
    date_trunc('month', release_time) AS month,
    COUNT(*)                          AS n_releases,
    COUNT(*) FILTER (WHERE is_prerelease) AS n_prereleases
FROM int_releases
GROUP BY ALL;
