"""Command-line entry point: ``python -m keystone.cli <stage|all>``."""
from __future__ import annotations

import argparse
import logging
import time

STAGES = ["ingest", "parse", "warehouse", "features", "tuning", "model", "graph",
          "survival", "score", "figures", "powerbi", "dashboard"]


def _features() -> None:
    from . import features
    from .config import PROCESSED
    rel = features.load_releases()
    features.build_training_frame(rel).to_parquet(PROCESSED / "training_frame.parquet", index=False)
    features.build_scoring_frame(rel).to_parquet(PROCESSED / "scoring_frame.parquet", index=False)


def run_stage(name: str) -> None:
    import importlib
    if name == "features":
        return _features()
    importlib.import_module(f"keystone.{name}").run()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Keystone: Python supply-chain fragility radar")
    ap.add_argument("stage", choices=STAGES + ["all"], help="pipeline stage to run")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    log = logging.getLogger("keystone")
    for stage in STAGES if args.stage == "all" else [args.stage]:
        t0 = time.perf_counter()
        log.info("=== %s ===", stage)
        run_stage(stage)
        log.info("=== %s done in %.1fs ===", stage, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
