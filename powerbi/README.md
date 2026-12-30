# Keystone – Power BI semantic model

Everything needed to build the Keystone report in Power BI Desktop. The pipeline
(`python -m keystone.cli powerbi`) writes the star schema below into `powerbi/data/`.

## Files

| File | Purpose |
|---|---|
| `data/*.csv` | Star-schema tables (UTF-8, comma-separated, ISO dates) |
| `load_keystone.pq` | Power Query (M) loader driven by one `KeystoneFolder` parameter |
| `measures.dax` | 22 DAX measures: risk KPIs, time intelligence, graph, SHAP, model quality |
| `keystone_theme.json` | Report theme. Colour-blind-validated categorical palette and reserved status colours |

## Model

```
                     dim_date (date_key)
                          │ 1
                          │
                          ▼ *
dim_package (package_key) ──1──────*── fact_release
      │ 1   │ 1   │ 1     │ 1
      │     │     │       └──────*── fact_vulnerability
      │     │     └──────────────*── fact_risk_score          (1:1 in practice)
      │     └────────────────────*── fact_shap_driver ──*──1── dim_feature
      └──1──*── bridge_dependency.dependent_key   (active)
      └──1──*── bridge_dependency.dependency_key  (INACTIVE, used via USERELATIONSHIP)

Disconnected helper tables: model_backtest_metrics, survival_curve, dormancy_persistence
```

| Relationship | Cardinality | Cross-filter | Active |
|---|---|---|---|
| dim_package[package_key] → fact_release[package_key] | 1:* | single | ✓ |
| dim_date[date_key] → fact_release[date_key] | 1:* | single | ✓ |
| dim_package[package_key] → fact_risk_score[package_key] | 1:* | single | ✓ |
| dim_package[package_key] → fact_shap_driver[package_key] | 1:* | single | ✓ |
| dim_feature[feature] → fact_shap_driver[feature] | 1:* | single | ✓ |
| dim_package[package_key] → fact_vulnerability[package_key] | 1:* | single | ✓ |
| dim_package[package_key] → bridge_dependency[dependent_key] | 1:* | single | ✓ |
| dim_package[package_key] → bridge_dependency[dependency_key] | 1:* | single | ✗ (role-playing) |

Mark `dim_date` as the date table (`date` column). Hide all `*_key` columns from report view.

## Suggested report pages

1. **Executive overview**: KPI cards (`Projects`, `Critical Projects`, `Elevated+ Projects`,
   `Expected Dormancies (18m)`, `Downloads at Risk`, `Backtest ROC-AUC (LightGBM)`), a tier donut,
   and a lens slicer (Early warning / Legacy exposure).
2. **Risk matrix**: scatter of `impact` (X) against `p_dormant` (Y), size = `downstream_downloads`,
   colour = `tier` (bind to `[Tier Colour]` via conditional formatting), tooltip page with
   `risk_drivers`.
3. **Project drill-through**: drill-through on `dim_package[display_name]`. Release timeline
   (`fact_release` by `dim_date[year_month]`), SHAP waterfall (bar of `fact_shap_driver[shap_value]`
   by `dim_feature[feature_label]`), dependents table via `[Direct Dependents]`.
4. **Ecosystem health**: `Releases Rolling 12M` and `Active Projects (12M)` over time; survival
   curves from `survival_curve` (line chart, legend = segment); `dormancy_persistence` column chart.
5. **Model quality**: matrix of `model_backtest_metrics` (rows = model, columns = metric, filter by
   snapshot). This makes the predictive claim auditable inside the report.

## Row-level security (optional demo)

Create a role `Maintainer` with the filter `dim_package[organization] = USERPRINCIPALNAME()` to
show the pattern of scoping a portfolio view to an organisation's own projects.
