"""Stage 3 - Warehouse.

Builds a local DuckDB warehouse by running the layered SQL models in
``keystone/sql`` in lexical order (staging -> intermediate -> marts).
"""
from __future__ import annotations

import logging

import duckdb

from .config import PROCESSED, SETTINGS, SQL_DIR, WAREHOUSE

log = logging.getLogger(__name__)


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(WAREHOUSE), read_only=read_only)
    # Release dates must not depend on the time zone of the machine running this.
    con.execute("SET TimeZone = 'UTC'")
    return con


def render(sql: str) -> str:
    return (sql.replace("{processed}", PROCESSED.as_posix())
               .replace("{cutoff}", SETTINGS.data_cutoff.strftime("%Y-%m-%d %H:%M:%S+00")))


def run() -> None:
    WAREHOUSE.parent.mkdir(parents=True, exist_ok=True)
    with connect() as con:
        for path in sorted(SQL_DIR.glob("*.sql")):
            log.info("running %s", path.name)
            con.execute(render(path.read_text()))
        for (name,) in con.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_type = 'BASE TABLE' ORDER BY 1"
        ).fetchall():
            n = con.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            log.info("  %-28s %9d rows", name, n)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
