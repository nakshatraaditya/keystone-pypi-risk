# Keystone: an early-warning radar for the Python supply chain

> **Which open-source packages is the Python world quietly standing on that are about to stop being maintained?**

Keystone crawls the full release history and dependency metadata of the **8,000 most-downloaded PyPI
projects** (158 billion downloads a month), learns from 10 years of history what a project looks like
in the 18 months before it goes silent, and combines that **likelihood** with each project's
**impact** (how much of PyPI transitively depends on it) into one number: the
**Keystone Fragility Index (KFI, 0–100)**.

![Risk matrix](reports/figures/04_risk_matrix.png)

## Headline results

| | |
|---|---|
| **Out-of-time ROC-AUC** | **0.851** on Dec 2024 projects (0.856 on Dec 2023), trained only on data that existed at the time. A "days since last release" rule scores 0.752 |
| **Top-decile lift** | **3.7×**: the riskiest 10% of projects contain 37% of all future dormancies |
| **Calibration** | Brier 0.086. Predicted probabilities can be summed: ~**578** of 5,462 currently active projects are expected to ship nothing in the next 18 months |
| **Keystones already silent** | **16 of the 100 most depended-on projects** have not released in over a year, including `colorama` (946 dependents), `h11`, `mdurl`, `sniffio`, `six` and `Jinja2` |
| **Early warnings** | `jmespath` (the query engine inside `boto3`), `annotated-types` (under `pydantic`), `iniconfig` (under `pytest`) and `python-dateutil` lead the active watchlist |
| **Maintainer risk** | 54% of top projects have exactly one PyPI owner and no organisation. Kaplan–Meier: solo projects keep releasing for a median of 13.6 years. Team-run projects haven't hit their median yet (log-rank p = 3e-43) |
| **Dead weight** | 407 dependency edges (in 309 top projects) only fire on end-of-life Pythons (≤ 3.9) and can be deleted. 38 std-lib backports are in the top 8,000, and 43 projects still pull one in on supported Pythons |

## What's inside

```
ingest ─► parse ─► warehouse (DuckDB SQL: staging → intermediate → marts)
                         │
        ┌────────────────┼──────────────────────┬───────────────────┐
   point-in-time      dependency graph      survival analysis    live scoring
   features ×18       (NetworkX: blast      (Kaplan–Meier +      (model + SHAP +
   snapshots          radius, PageRank)     log-rank, from       empirical persistence
        │                                    scratch)             → KFI + risk flags)
   tuning ► model (LightGBM, Platt-calibrated, out-of-time backtest vs 2 baselines)
                         │
        figures (PNG) · interactive HTML dashboard · Power BI star schema + DAX
```

| Skill area | Where it shows |
|---|---|
| Data engineering | Async, resumable, rate-limited crawler (`ingest.py`); layered SQL models in DuckDB (`sql/`); typed Parquet; idempotent stages behind one CLI |
| Analytics / SQL | Window functions, `QUALIFY`, `FILTER`, layered marts (`sql/03_marts.sql`) |
| ML engineering | Leakage-safe point-in-time features, time-aware train/validation/test design, tuning on a separate validation snapshot, calibration, bootstrap CIs, baselines |
| Statistics | Kaplan–Meier with Greenwood log-log CIs and a log-rank test, implemented and unit-tested against a textbook example |
| Graph analytics | Reverse-reachability blast radius, PageRank, environment-marker evaluation across 18 Python × OS combinations |
| Explainability | Per-project SHAP drivers in plain English ("releases in last 12 months; days since last release") |
| BI | Power BI star schema (8 tables + 3 helpers), 22 DAX measures incl. time intelligence & `USERELATIONSHIP`, M loader, colour-blind-safe theme |
| Software quality | 17 unit tests, ruff, CI workflow, Makefile, pinned config in one place |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install
make all          # ~6 minutes; the PyPI crawl is cached under data/raw and resumable
open dashboard/index.html
make test
```

Individual stages: `python -m keystone.cli {ingest,parse,warehouse,features,tuning,model,graph,survival,score,figures,powerbi,dashboard}`.

## Method in one minute

1. **Universe.** Top 8,000 projects by 30-day downloads (hugovk/top-pypi-packages), full PyPI JSON per project.
2. **Target.** At snapshot *T*, take every project that released in the prior 12 months. Label = 1 if it
   ships **nothing** in (*T*, *T* + 18 months]. 18 snapshots, Jun 2016 → Dec 2024, give 57,795 labelled rows
   (≈12% positive).
3. **Features.** 28 behavioural features rebuilt *as of T* from release history only: cadence, recency,
   trend, overdue ratio, version semantics, binary-wheel build matrix, size growth. Current-only metadata
   (maintainers, classifiers) is **deliberately excluded** from the model: using 2026 metadata for a 2018
   snapshot would leak the future.
4. **Evaluation.** For test snapshot *T*, train only on snapshots whose 18-month label window had closed
   by *T*. Hyper-parameters were chosen on a separate 2022-06 validation snapshot ([model_selection.md](reports/model_selection.md)).
5. **Impact.** Runtime dependency graph (optional extras and markers false on all supported Pythons removed).
   Impact = log₁₀ of monthly downloads of all transitive dependents, scaled 1M → 0, largest → 1.
6. **KFI** = 100 × likelihood × impact. Active projects use the model; projects already silent >12 months
   use the measured probability that silence that long persists another 18 months (41% → 87%).

![Backtest](reports/figures/01_backtest.png)
![Survival](reports/figures/03_survival.png)

## Honest limitations

* **Dormant ≠ broken.** Some libraries are simply finished (`six`, `mdurl`). The KFI says *where to look*.
  The flags (solo maintainer, known vulnerabilities, CPython wheel lag, std-lib backport) help decide *what to do*.
* **Survivorship.** The universe is *today's* top 8,000, so projects that died and fell out of the rankings
  are under-represented in history. This makes historical dormancy rates conservative.
* **Release ≠ maintenance.** Issue triage and security fixes on `main` are invisible without the GitHub API,
  which this build intentionally doesn't use (rate limits, reproducibility).
* LightGBM beats logistic regression by a small margin (ROC-AUC +0.005, PR-AUC +0.011). That's within the
  bootstrap CIs, so the honest reading is "the signal is mostly linear in well-engineered features". The
  tree model is kept for its native missing-value handling and exact SHAP explanations.

See **[REPORT.md](REPORT.md)** for the full write-up.

## Repository layout

```
src/keystone/      pipeline package (one module per stage) + sql/ models
tests/             unit tests (parsing, leakage guards, KM maths, graph, calibration)
reports/           figures, backtest metrics, model selection
dashboard/         self-contained interactive HTML dashboard
powerbi/           star-schema CSVs, DAX measures, M loader, theme, model guide
data/processed/    small derived tables (raw crawl and warehouse are git-ignored)
```

Data: PyPI JSON API and [hugovk/top-pypi-packages](https://github.com/hugovk/top-pypi-packages), snapshot 2026-12-15.
