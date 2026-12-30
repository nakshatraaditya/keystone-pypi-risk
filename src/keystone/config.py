"""Central configuration for the Keystone pipeline.

Every tunable lives here so that a run is fully reproducible from one place.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
WAREHOUSE = DATA / "keystone.duckdb"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
POWERBI = ROOT / "powerbi"
DASHBOARD = ROOT / "dashboard"
SQL_DIR = Path(__file__).resolve().parent / "sql"

TOP_PACKAGES_URL = (
    "https://raw.githubusercontent.com/hugovk/top-pypi-packages/main/"
    "top-pypi-packages.min.json"
)
PYPI_JSON_URL = "https://pypi.org/pypi/{name}/json"


@dataclass(frozen=True)
class Settings:
    # Universe: the N most-downloaded PyPI projects over the last 30 days.
    universe_size: int = 8000
    # Polite crawling of the PyPI JSON API.
    max_concurrency: int = 16
    max_retries: int = 4
    # Prediction problem: is a currently *active* project going to ship
    # nothing at all in the next `horizon_months`?
    horizon_months: int = 18
    # A project is "active" at a snapshot if it released in the prior N months.
    active_window_months: int = 12
    # Snapshot grid (every 6 months). The final snapshot must leave a full
    # horizon of observed future before `data_cutoff`.
    first_snapshot: str = "2016-06-30"
    snapshot_step_months: int = 6
    # Out-of-time evaluation: the model is trained only on snapshots whose
    # labels were fully observable *before* the test snapshot.
    test_snapshots: tuple[str, ...] = ("2023-12-31", "2024-12-31")
    random_state: int = 42
    data_cutoff: datetime = field(
        default_factory=lambda: datetime(2026, 12, 15, tzinfo=UTC)
    )


SETTINGS = Settings()
