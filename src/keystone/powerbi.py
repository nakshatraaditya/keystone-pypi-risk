"""Stage 10 - Power BI semantic-model export.

Writes a star schema as CSV into ``powerbi/data`` plus the artefacts a Power
BI developer needs to rebuild the report in minutes: DAX measures, a Power
Query (M) loader, a report theme and a model description (see powerbi/).

    dim_package ─┬─< fact_release >── dim_date
                 ├─< fact_risk_score
                 ├─< fact_shap_driver >── dim_feature
                 └─< bridge_dependency (dependent / dependency, role-playing)
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from . import survival
from .config import POWERBI, PROCESSED, REPORTS
from .score import FEATURE_LABELS
from .warehouse import connect

log = logging.getLogger(__name__)

OUT = POWERBI / "data"


def _write(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False, date_format="%Y-%m-%d")
    log.info("%-22s %8d rows", name, len(df))


def run() -> None:
    scores = pd.read_parquet(PROCESSED / "keystone_scores.parquet")
    with connect(read_only=True) as con:
        act = con.execute("SELECT * FROM mart_package_activity").df()
        rel = con.execute("""
            SELECT package, version, release_date, is_prerelease, is_calver,
                   n_files, n_wheels, n_platform_wheels, total_bytes, release_seq
            FROM int_releases""").df()
        edges = con.execute("SELECT * FROM int_runtime_edges").df()
        eol = con.execute("SELECT * FROM int_eol_only_edges").df()
        vulns = con.execute("SELECT * FROM stg_vulnerabilities").df()
    # Surrogate keys over the full universe (a project may have no scoreable release).
    keys = {p: i for i, p in enumerate(sorted(act["package"]), start=1)}

    # ---------------------------------------------------------------- dims
    dim = act.merge(scores[["package", "lens", "segment", "flag_solo_maintainer", "flag_known_vulns",
                            "flag_cpython_lag", "flag_stdlib_backport", "team_size"]],
                    on="package", how="left")
    dim.insert(0, "package_key", dim["package"].map(keys))
    dim = dim[["package_key", "package", "display_name", "summary", "license", "dev_status",
               "requires_python", "repo_url", "organization", "team_size", "has_compiled_code",
               "first_release", "last_release", "activity_band", "lens", "segment",
               "flag_solo_maintainer", "flag_known_vulns", "flag_cpython_lag",
               "flag_stdlib_backport", "download_rank", "downloads_30d"]]
    for c in ("first_release", "last_release"):
        dim[c] = pd.to_datetime(dim[c]).dt.date
    _write(dim, "dim_package")

    dates = pd.DataFrame({"date": pd.date_range("2005-01-01", "2026-12-31", freq="D")})
    dates["date_key"] = dates["date"].dt.strftime("%Y%m%d").astype(int)
    dates["year"] = dates["date"].dt.year
    dates["quarter"] = "Q" + dates["date"].dt.quarter.astype(str)
    dates["month"] = dates["date"].dt.month
    dates["month_name"] = dates["date"].dt.strftime("%b")
    dates["year_month"] = dates["date"].dt.strftime("%Y-%m")
    _write(dates[["date_key", "date", "year", "quarter", "month", "month_name", "year_month"]], "dim_date")

    _write(pd.DataFrame([{"feature": k, "feature_label": v} for k, v in FEATURE_LABELS.items()]),
           "dim_feature")

    # ---------------------------------------------------------------- facts
    rel.insert(0, "package_key", rel["package"].map(keys))
    rel["date_key"] = pd.to_datetime(rel["release_date"]).dt.strftime("%Y%m%d").astype(int)
    _write(rel.drop(columns=["package", "release_date"]), "fact_release")

    risk = scores[["package", "p_dormant", "impact", "kfi", "kfi_rank", "tier", "lens",
                   "risk_drivers", "protective_factors", "direct_dependents", "transitive_dependents",
                   "downstream_downloads", "pagerank", "days_since_last", "rel_last_365d",
                   "n_flags", "n_vulns_latest"]].copy()
    risk.insert(0, "package_key", risk.pop("package").map(keys))
    _write(risk, "fact_risk_score")

    shap_long = (pd.read_parquet(PROCESSED / "shap_values.parquet").reset_index()
                 .melt(id_vars="package", var_name="feature", value_name="shap_value"))
    shap_long = shap_long[shap_long["shap_value"].abs() > 0.01]
    shap_long.insert(0, "package_key", shap_long.pop("package").map(keys))
    _write(shap_long, "fact_shap_driver")

    edges = edges.assign(dependent_key=edges["dependent"].map(keys),
                         dependency_key=edges["dependency"].map(keys), live_on_supported_python=True)
    eol = eol[eol["dependency"].isin(keys) & eol["dependent"].isin(keys)]
    eol = eol.assign(dependent_key=eol["dependent"].map(keys),
                     dependency_key=eol["dependency"].map(keys), live_on_supported_python=False)
    cols = ["dependent_key", "dependency_key", "live_on_supported_python"]
    _write(pd.concat([edges[cols], eol[cols]]).drop_duplicates(cols[:2]), "bridge_dependency")

    vulns = vulns[vulns["package"].isin(keys)].copy()
    vulns.insert(0, "package_key", vulns.pop("package").map(keys))
    _write(vulns, "fact_vulnerability")

    # ------------------------------------------------- model-quality tables
    metrics = json.loads((REPORTS / "backtest_metrics.json").read_text())
    rows = [{"test_snapshot": snap, "model": model, "metric": k, "value": v}
            for snap, res in metrics.items()
            for model, m in res.items() if model != "train_snapshots"
            for k, v in m.items() if not isinstance(v, list)]
    _write(pd.DataFrame(rows), "model_backtest_metrics")

    curves = survival.run()["curves"]
    km_rows = [{"segment": seg, "years": t, "survival": s, "ci_lower": lo, "ci_upper": hi}
               for seg, km in curves.items()
               for t, s, lo, hi in zip(km.timeline, km.survival, km.lower, km.upper)]
    _write(pd.DataFrame(km_rows), "survival_curve")
    _write(pd.read_csv(PROCESSED / "dormancy_persistence.csv"), "dormancy_persistence")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
