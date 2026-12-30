# Keystone: Project Report

**An early-warning radar for fragile projects in the Python software supply chain**

Data snapshot: 15 December 2026 · Universe: the 8,000 most-downloaded PyPI projects · Code: `src/keystone/`

---

## 1. Executive summary

Modern software is assembled from thousands of open-source packages. Many of the most critical ones
are maintained by one or two volunteers. When such a package stops being maintained, nothing visibly
breaks at first. The risk builds up silently until a security issue, a new Python release or a
breaking change in a neighbour exposes it. The `xz` backdoor, `left-pad` and the Log4Shell response
all came from this kind of quiet dependency.

**Keystone** turns that concern into a measurable, ranked and explainable signal for the Python
ecosystem:

* It ingests **627,126 releases** and **~73,000 dependency declarations** from the PyPI JSON API for
  the 8,000 most-downloaded projects (together **158 billion downloads a month**).
* A **LightGBM model**, trained only on information available at each point in time, predicts whether an
  actively maintained project will **ship nothing in the next 18 months**. On two out-of-time test years
  it reaches **ROC-AUC 0.851–0.856** (95% CI 0.836–0.869), against **0.752** for the obvious heuristic
  "days since last release". Its riskiest decile contains **37%** of all future dormancies (**3.7× lift**),
  and its probabilities are calibrated (Brier 0.086).
* A **dependency graph** (24k runtime edges) measures each project's **blast radius**: how many
  projects, and how many monthly downloads, sit on top of it.
* Likelihood × impact gives the **Keystone Fragility Index (KFI)**. It is delivered through an
  interactive HTML dashboard, a Power BI semantic model and SHAP explanations for every project.

**Key findings**

1. **16 of the 100 most depended-on Python projects have not released in over a year.** Among them are
   `colorama` (946 dependent projects, 1,512 days silent), `mdurl` (490), `h11` (775), `sniffio` (317),
   `six` (320) and `Jinja2` (675).
2. **Early warnings among still-active projects:** `jmespath` (the query engine under `boto3`/`botocore`,
   5.9 B downstream downloads a month, 52% risk of an 18-month silence), `annotated-types` (under
   `pydantic`, 49%), `iniconfig` (under `pytest`, 41%) and `python-dateutil` (32%).
3. **Silence is sticky.** A project silent for 12–18 months has a 41% chance of staying silent for another
   18 months. After 6+ years that rises to 87%.
4. **Solo maintenance is the clearest structural risk.** 54% of the top 8,000 projects have a single PyPI
   owner and no organisation. Kaplan–Meier analysis shows that solo-maintained projects keep releasing for
   a median of **13.6 years**, while team- and organisation-run projects haven't reached their median in
   the 20-year window. The gap is significant (log-rank χ² = 190, p ≈ 10⁻⁴³). The 5-year survival rates are
   79% and 91%.
5. **Dead weight is common.** 407 dependency edges in 309 top projects only apply to end-of-life Pythons
   (≤ 3.9) and could simply be deleted. 98 compiled projects ship no binary wheels for CPython 3.14 or 3.15.

---

## 2. The problem

Engineering, security and platform teams have to answer questions like these:

* *Which of our transitive dependencies are likely to become unmaintained, before it happens?*
* *Where would a single maintainer stepping away hurt the most?*
* *Which risks are real, and which are just "finished" software that rarely needs releases?*

Existing tools (OpenSSF Scorecard, Snyk/Socket advisories, deps.dev) mostly report the **current state**:
known CVEs, repository hygiene, last commit date. They don't **forecast**. "Last release > N days ago" is a
lagging indicator: by the time it fires, the project has already gone quiet. Keystone adds a
**forward-looking, calibrated probability** and pairs it with a **quantified impact**, so the two can be
traded off in one prioritised list.

**Why this is a strong portfolio problem.** It is a real business problem with no ready-made dataset. The
data had to be collected, modelled and labelled from scratch. The setup also contains several traps
(time leakage, survivorship bias, confusing finished software with abandoned software) that a careful
analyst has to handle explicitly.

---

## 3. Data

| Source | What | Volume |
|---|---|---|
| [hugovk/top-pypi-packages](https://github.com/hugovk/top-pypi-packages) | 30-day download counts (from the PyPI BigQuery dataset), snapshot 2026-12-01 | top 8,000 of 15,000 |
| PyPI JSON API `pypi.org/pypi/<name>/json` | every release and file (upload time, wheel tags, size, yanked), `requires_dist`, classifiers, ownership roles, OSV vulnerabilities for the latest version | 7,999 documents, 627,126 releases, 72,954 requirements, 13,962 owner roles |

The crawl (`ingest.py`) is asynchronous (16 concurrent connections), retries with exponential back-off,
caches each response as gzip'd JSON and is idempotent. A full crawl takes about two minutes, and
re-runs only fetch what's missing.

**Parsing** (`parse.py`) normalises project names (PEP 503) and parses versions with `packaging`
(pre-releases, calendar versioning, invalid legacy versions). It extracts binary-wheel tags to detect
compiled code and the newest CPython it was built for. It also evaluates every dependency's environment
marker against **36 supported environments** (CPython 3.10–3.15 × Linux/Windows/macOS × x86-64/ARM64), so
that `backports.zoneinfo; python_version < "3.9"` doesn't count as a live dependency.

**Warehouse** (`warehouse.py`, `sql/`): a layered DuckDB model in the style of dbt.

* `01_staging`: typed views over Parquet.
* `02_intermediate`: `int_releases` (yanked releases removed, release sequence and previous-release gap
  via window functions), `int_runtime_edges`, `int_eol_only_edges`.
* `03_marts`: `mart_package_activity` (activity band, cadence, compiled flag) and `mart_releases_by_month`.

---

## 4. Approach

### 4.1 Framing the prediction target

> At snapshot date *T*, for every project that released something in the previous 12 months and is at least
> 6 months old: **will it publish no release at all in (*T*, *T* + 18 months]?**

* A release is the one maintenance signal that is public, timestamped and comparable across all
  projects.
* 18 months is long enough to separate a normal pause from dormancy, and short enough to act on.
* Snapshots every 6 months from June 2016 to December 2024 (the last date with a full 18-month future
  before the cut-off) give **57,795 labelled project-snapshots**, with a stable positive rate of 10–13%.

### 4.2 Point-in-time feature engineering (`features.py`)

For every snapshot, each project's history is **rebuilt from only the releases uploaded on or before *T***.
That produces 28 features in six families:

| Family | Examples |
|---|---|
| Recency | days since last release, days since last *stable* release |
| Cadence | releases in last 90/180/365 days and 12–24 months ago, median/mean gap of the last 10 releases, irregularity (CV of gaps), longest silence ever |
| Momentum | trend ratio (last 12 vs prior 12 months), share of all releases in last year, **overdue ratio** (silence ÷ typical gap) |
| Version semantics | major version, still on 0.x, calendar versioning, number of major bumps, time since last major/minor bump, pre-release share |
| Build complexity | binary wheels in latest release, ever compiled, files per release |
| Size | size of latest release, 2-year size growth |

**Leakage controls.** PyPI only exposes *current* metadata (maintainer list, classifiers, dependencies).
Using it for a 2018 snapshot would let the model peek at the future: a project that later added
co-maintainers obviously survived. These fields are therefore **excluded from the model** and used only
in the live risk flags. A unit test (`test_features_only_use_the_past`) checks that future releases
never influence a snapshot's features.

### 4.3 Validation design

```
2016-06 ... 2020-12 │ 2022-06            │ 2022-06 ... 2023-06 │ 2023-12 │ 2024-12
 train (tuning)     │ VALIDATION (tuning)│ train (backtest)    │ TEST 1  │ TEST 2
```

* **Model selection** used one validation snapshot (2022-06) with training data whose labels had closed
  by then. Results are in `reports/model_selection.md`.
* **Out-of-time backtest:** for each test snapshot, the model was trained only on snapshots whose
  18-month label windows had **fully closed by the test date**. This mirrors what could actually have
  been known then (`train_test_split_oot`, guarded by a unit test).
* **Calibration:** Platt scaling fitted on the most recent training snapshot. It is strictly monotonic,
  so the ranking and AUC are untouched. Isotonic regression was tried first and rejected because its ties
  reduced AUC.
* **Uncertainty:** 500-sample bootstrap 95% CIs for ROC-AUC.

### 4.4 Models

| Model | Role |
|---|---|
| Recency rule (rank by days since last release) | The heuristic a practitioner would use today |
| Logistic regression (signed-log transform, standardised, L2) | Strong, interpretable linear baseline |
| **LightGBM** (7 leaves, ≥300 samples per leaf, 300 trees, lr 0.03, subsampling, L2) + Platt | Production model |

### 4.5 Impact: the dependency graph (`graph.py`)

A directed graph has an edge *dependent → dependency* for each runtime requirement inside the universe:
24k edges, a 6.6k-node weakly connected core, cycles present. Optional extras and edges that don't fire
on any supported Python are excluded. For each node, reverse reachability gives:

* **direct / transitive dependents**,
* **downstream downloads**: monthly downloads of every project that transitively depends on it,
* **PageRank**.

**Impact** = log₁₀(downstream downloads) scaled so that 1 M/month → 0 and the largest keystone
(`typing-extensions`, 44.5 B/month downstream) → 1. The log scale keeps the difference between
"3 dependents" and "a third of PyPI" visible, which an earlier percentile-based version flattened.

### 4.6 Likelihood for projects that are already quiet

Projects silent for more than 12 months are outside the model's training population. For them, the
likelihood is the **empirical probability that a project silent for that long stays silent for another
18 months**, measured over all 18 historical snapshots (20,321 observations):

| Already silent | 12–18 mo | 18–24 mo | 2–3 y | 3–4 y | 4–6 y | 6+ y |
|---|---|---|---|---|---|---|
| P(still silent 18 months later) | 41% | 51% | 61% | 71% | 78% | 87% |

### 4.7 The Keystone Fragility Index

**KFI = 100 × likelihood × impact.** Tiers: Critical ≥ 50, Elevated 25–50, Watch 10–25, Low < 10.

The results are shown in two lenses: **Early warning** (active projects, model likelihood) and
**Legacy exposure** (already quiet, empirical likelihood). Each project also carries flags that the
KFI deliberately doesn't price in, but that decide what action fits:

| Flag | Count | Rule |
|---|---|---|
| Solo maintainer | 4,315 | ≤ 1 PyPI owner/maintainer and no organisation account |
| Known vulnerabilities | 21 | OSV advisories against the latest release, per PyPI |
| CPython lag | 98 | version-specific binary wheels, newest build older than CPython 3.14 (abi3 exempt) |
| Std-lib backport | 38 | back-port of a standard-library module: usually safe to remove |

### 4.8 Survival analysis (`survival.py`)

The **Kaplan–Meier estimator** (Greenwood variance, log-log CIs) and the **log-rank test** are implemented
from scratch and unit-tested against a textbook example. The event is the last release falling more than
18 months before the cut-off. Projects still releasing are right-censored.

### 4.9 Explainability

SHAP `TreeExplainer` values are computed for every active project. The three largest positive
contributions are translated into plain English, for example
*"releases in last 12 months; days since last release; how overdue the next release is"*. They appear in
the dashboard, the Power BI model (`fact_shap_driver`) and the scores table.

---

## 5. Results

### 5.1 Predictive performance (out-of-time)

| Test snapshot | Model | ROC-AUC [95% CI] | PR-AUC | Brier | Precision @ top 10% | Lift @ 10% |
|---|---|---|---|---|---|---|
| 2023-12 (n=4,437, 11.9% positive) | Recency rule | 0.751 [0.730, 0.772] | 0.271 | n/a* | 31.6% | 2.66× |
| | Logistic regression | 0.851 [0.836, 0.864] | 0.394 | 0.0859 | 44.0% | 3.70× |
| | **LightGBM (calibrated)** | **0.856 [0.843, 0.869]** | **0.405** | **0.0843** | 44.0% | 3.70× |
| 2024-12 (n=4,772, 12.2% positive) | Recency rule | 0.752 [0.733, 0.770] | 0.271 | n/a* | 32.7% | 2.68× |
| | Logistic regression | 0.845 [0.831, 0.859] | 0.413 | 0.0873 | 45.1% | 3.69× |
| | **LightGBM (calibrated)** | **0.851 [0.836, 0.864]** | **0.425** | **0.0856** | 45.1% | 3.69× |

\* The recency rule produces a ranking, not a probability.

**How to read this:**

* Both learned models beat the heuristic by about 0.10 AUC with non-overlapping CIs. **Cadence and momentum
  carry real information beyond recency.**
* LightGBM's edge over logistic regression is small and within the CIs. The honest conclusion is that,
  with well-engineered features, the signal is mostly smooth and monotonic. This is also why shallow trees
  won the tuning. LightGBM is kept for its native missing-value handling, slightly better PR-AUC and Brier,
  and exact SHAP values.
* Performance is **stable across two different future years**, which is the property that matters for
  an early-warning tool.

![Backtest](reports/figures/01_backtest.png)

### 5.2 What drives the prediction

![SHAP](reports/figures/02_shap_importance.png)

The strongest signal is **release volume in the last 12 months**. Next come **days since last release**,
the **average gap between releases**, release volume in the **last 6 months** and **12–24 months ago**,
and **time since the last minor version bump**. Together these say something simple: a project
whose rhythm is slowing relative to *its own* history is at risk. That is why the model beats a fixed
"days since" threshold. 200 days of silence is alarming for a weekly-release project and normal for an
annual one.

### 5.3 The watchlists

**Early warning: active today, highest KFI**

| Project | Sits under | Transitive dependents | Downstream downloads / month | P(no release in 18 mo) | KFI |
|---|---|---|---|---|---|
| jmespath | boto3, botocore, AWS CLI | 187 | 5.9 B | 52% | 42.4 |
| annotated-types | pydantic | 961 | 8.1 B | 49% | 40.9 |
| webencodings | html5lib, bleach | 23 | 410 M | 58% | 32.6 |
| pure-eval | IPython stack | 51 | 455 M | 54% | 31.2 |
| jupyter-server-terminals | Jupyter | 17 | 210 M | 61% | 30.6 |
| iniconfig | pytest | 144 | 2.6 B | 41% | 30.5 |
| smmap | GitPython | 61 | 445 M | 53% | 30.1 |
| python-dateutil | pandas, botocore | 998 | 10.2 B | 32% | 27.2 |

**Legacy exposure: already silent, highest KFI**

| Project | Days silent | Transitive dependents | KFI | Note |
|---|---|---|---|---|
| colorama | 1,512 | 946 | 64.7 | Critical |
| mdurl | 1,583 | 490 | 59.5 | Critical, solo maintainer |
| text-unidecode | 2,663 | 112 | 48.6 | solo maintainer |
| ptyprocess | 2,177 | 70 | 47.8 | |
| requests-toolbelt | 1,324 | 120 | 47.3 | |
| async-timeout | 768 | 389 | 46.1 | functionality now in `asyncio.timeout` (3.11+) |
| sniffio | 1,023 | 317 | 45.0 | organisation-owned |
| h11 | 600 | 775 | 43.2 | |

Some of these are finished, stable libraries rather than abandoned ones. The point is not that
`colorama` is broken. The point is that a large share of the ecosystem depends on it, and **nobody
would notice if its maintainers had left**. That is exactly the situation in which supply-chain
incidents happen.

### 5.4 Ecosystem-level findings

![Survival](reports/figures/03_survival.png)

| Segment | n | 5-year "still releasing" | 10-year | Median lifetime |
|---|---|---|---|---|
| Solo maintainer | 4,216 | 78.9% | 59.7% | 13.6 years |
| Team or organisation | 3,674 | 90.7% | 75.8% | not reached |
| Pure Python | 6,544 | 83.2% | 64.8% | 14.8 years |
| Compiled extension | 1,346 | 91.8% | 85.2% | not reached |
| ≥ 10 dependents | 724 | 95.5% | 83.6% | not reached |

All three splits are significant (log-rank p < 10⁻¹⁹). Compiled projects last longer, which is plausible
because they need ongoing work to support each new CPython and tend to have institutional backing. The
98 compiled projects that have fallen behind on CPython wheels stand out against that background.

![Persistence](reports/figures/05_dormancy_persistence.png)

---

## 6. Deliverables

| Deliverable | Path | For |
|---|---|---|
| Reproducible pipeline (12 stages, one CLI, Makefile) | `src/keystone/`, `Makefile` | DS / MLE reviewers |
| DuckDB warehouse with layered SQL models | `src/keystone/sql/`, `data/keystone.duckdb` | Data analyst / analytics engineer |
| Interactive dashboard (single HTML file, works offline) | `dashboard/index.html` | Everyone |
| Power BI semantic model: star schema, 22 DAX measures, M loader, theme, page spec | `powerbi/` | Power BI developer roles |
| Scores for all 7,998 projects with SHAP drivers | `data/processed/keystone_scores.parquet`, `powerbi/data/fact_risk_score.csv` | Analysts |
| Figures, backtest metrics, model-selection log | `reports/` | Report readers |
| Unit tests (17), ruff config, GitHub Actions CI | `tests/`, `pyproject.toml`, `.github/` | Engineering reviewers |

---

## 7. Technologies and techniques

* **Python 3.13**: pandas, NumPy, SciPy, `packaging`
* **Data engineering**: aiohttp (async crawling, back-off, resumable cache), Parquet/PyArrow, **DuckDB** (SQL
  window functions, `QUALIFY`, `FILTER`, layered models)
* **Machine learning**: LightGBM, scikit-learn (logistic regression pipeline, Platt calibration, metrics),
  out-of-time backtesting, bootstrap CIs, cumulative-gains and lift analysis
* **Explainability**: SHAP TreeExplainer, translated into plain-English driver strings
* **Statistics**: Kaplan–Meier and log-rank implemented from first principles, empirical hazard of
  persistence
* **Graph analytics**: NetworkX reverse reachability, PageRank, PEP 508 marker evaluation
* **Visualisation & BI**: matplotlib (static), Plotly + vanilla JS (dashboard), Power BI (star schema,
  DAX time intelligence, `USERELATIONSHIP` role-playing keys, RLS pattern). The palette was checked for
  colour-vision deficiencies.
* **Quality**: pytest, ruff, GitHub Actions, Makefile, centralised configuration

---

## 8. Limitations and next steps

**Limitations**

1. **Dormancy is a proxy.** Release silence is not the same as abandonment. Finished libraries are a known
   false-positive class. The flags and the two lenses help, but a human still has to make the call.
2. **Survivorship bias.** The universe is today's top 8,000. Projects that died and dropped out of the
   rankings are missing from history, so historical dormancy rates, and therefore the calibrated
   probabilities, are conservative.
3. **Metadata is current-only.** Maintainer counts and organisation ownership couldn't be used as model
   features without leaking the future. They inform flags and the survival analysis only.
4. **Download counts include CI and mirror traffic**, so impact measures installation volume rather
   than human usage.
5. **Vulnerability data** covers only the latest release, as exposed by the PyPI JSON API.

**Next steps**

* Add GitHub/GitLab activity (commits, issue response times, contributor concentration) through a
  token-authenticated, cached collector, and test whether it adds lift over release history.
* Rebuild historical maintainer sets from release-uploader data (PyPI BigQuery) to bring bus-factor
  features into the model without leakage.
* Use survival-native models (discrete-time hazard or gradient-boosted Cox) to forecast *when*, not just
  *whether*.
* Package the scorer as a CLI that reads a `requirements.txt` or lockfile and reports a project's own
  exposure. That would make the work directly usable by engineering teams.

---

## 9. How to reproduce

```bash
make install
make all      # ~6 min (crawl ~2 min the first time, then cached)
make test
```

All tunables (universe size, horizon, snapshot grid, test years, seed, cut-off) live in
`src/keystone/config.py`.

*This project was built with the help of Claude Code (Anthropic's AI coding assistant).*
