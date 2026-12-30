-- Staging layer: typed views straight over the Parquet produced by parse.py.
-- {processed} is substituted by warehouse.py at build time.
CREATE OR REPLACE VIEW stg_packages        AS SELECT * FROM read_parquet('{processed}/packages.parquet');
CREATE OR REPLACE VIEW stg_releases        AS SELECT * FROM read_parquet('{processed}/releases.parquet');
CREATE OR REPLACE VIEW stg_dependencies    AS SELECT * FROM read_parquet('{processed}/dependencies.parquet');
CREATE OR REPLACE VIEW stg_owners          AS SELECT * FROM read_parquet('{processed}/owners.parquet');
CREATE OR REPLACE VIEW stg_vulnerabilities AS SELECT * FROM read_parquet('{processed}/vulnerabilities.parquet');
