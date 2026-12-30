-- Intermediate layer: cleaned, de-duplicated building blocks.

-- Only "real" releases count as signs of life: drop yanked releases and
-- anything without a parseable upload time.
CREATE OR REPLACE TABLE int_releases AS
SELECT
    package,
    version,
    release_time,
    CAST(release_time AS DATE)                                   AS release_date,
    is_prerelease,
    is_calver,
    major, minor, micro,
    n_files, n_wheels, n_platform_wheels, has_sdist, total_bytes, max_cp_minor, has_abi3,
    ROW_NUMBER() OVER (PARTITION BY package ORDER BY release_time) AS release_seq,
    LAG(release_time) OVER (PARTITION BY package ORDER BY release_time) AS prev_release_time
FROM stg_releases
WHERE NOT yanked AND release_time IS NOT NULL;

-- Runtime dependency edges inside the universe. Optional extras are excluded
-- (they don't propagate to everyone who installs the parent), and so are
-- edges whose environment marker is false on every supported CPython (3.10+)
-- on Linux, Windows and macOS (x86-64 and ARM64).
CREATE OR REPLACE TABLE int_runtime_edges AS
SELECT DISTINCT d.package AS dependent, d.dependency AS dependency
FROM stg_dependencies d
JOIN stg_packages p ON p.package = d.dependency
WHERE NOT d.is_optional AND d.live_on_supported_python;

-- Edges inactive on every supported CPython: ~97% are pins to end-of-life
-- Pythons (removable dead weight), the rest PyPy- or exotic-platform-only.
CREATE OR REPLACE TABLE int_eol_only_edges AS
SELECT DISTINCT d.package AS dependent, d.dependency, d.marker
FROM stg_dependencies d
WHERE NOT d.is_optional AND NOT d.live_on_supported_python;
