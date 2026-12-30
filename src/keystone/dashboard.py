"""Stage 11 - Interactive, self-contained HTML dashboard (Keystone Radar).

One file, no server: Plotly charts plus a searchable, filterable watchlist
driven by embedded JSON. Open ``dashboard/index.html`` in any browser.
"""
from __future__ import annotations

import html
import json
import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.io import to_html

from . import survival
from .config import DASHBOARD, PROCESSED, REPORTS, SETTINGS
from .score import FEATURE_LABELS

log = logging.getLogger(__name__)

S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TIER_COLOURS = {"Critical": "#dc3c3d", "Elevated": "#f18a59", "Watch": "#fbb315", "Low": "#0aac23"}
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def _layout(fig: go.Figure, title: str, height: int = 380, **kw) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=14, color=INK)),
        height=height, margin=kw.pop("margin", dict(l=56, r=16, t=48, b=48)), paper_bgcolor="white",
        plot_bgcolor="white", font=dict(family=FONT, size=12, color=INK2),
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT, color=INK)),
        legend=dict(orientation="h", y=-0.2, x=0), **kw)
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    return fig


def risk_matrix(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for tier in ["Low", "Watch", "Elevated", "Critical"]:
        sub = df[df["tier"] == tier]
        fig.add_trace(go.Scattergl(
            x=sub["impact"], y=sub["likelihood"], mode="markers", name=tier,
            marker=dict(size=np.clip(np.log10(sub["downstream_downloads"].clip(lower=1)) - 4, 4, 14),
                        color=TIER_COLOURS[tier], opacity=0.75 if tier != "Low" else 0.35,
                        line=dict(width=1, color="white")),
            customdata=np.stack([sub["display_name"], sub["kfi"], sub["transitive_dependents"],
                                 sub["lens"], sub["risk_drivers"]], axis=-1),
            hovertemplate=("<b>%{customdata[0]}</b><br>KFI %{customdata[1]:.1f} · %{customdata[3]}"
                           "<br>P(dormant 18m) %{y:.0%} · impact %{x:.2f}"
                           "<br>%{customdata[2]:,} projects depend on it"
                           "<br><i>%{customdata[4]}</i><extra></extra>")))
    for k in (10, 25, 50):
        xs = np.linspace(k / 100, 1, 60)
        fig.add_trace(go.Scatter(x=xs, y=k / 100 / xs, mode="lines", hoverinfo="skip",
                                 line=dict(color=AXIS, width=1, dash="dot"), showlegend=False))
        fig.add_annotation(x=1, y=k / 100, text=f"KFI {k}", showarrow=False, xanchor="right",
                           yanchor="bottom", font=dict(size=10, color=INK2))
    fig.update_xaxes(title="Impact: downstream blast radius (log scale, 0–1)", range=[0, 1.02])
    fig.update_yaxes(title="Likelihood: P(no release in 18 months)", range=[0, 1], tickformat=".0%")
    return _layout(fig, "Risk matrix: every project in the universe", height=460)


def survival_chart() -> go.Figure:
    curves = survival.run()["curves"]
    fig = go.Figure()
    for seg, colour in [("team:Team or organisation", S1), ("team:Solo maintainer", S2)]:
        km = curves[seg]
        label = seg.split(":")[1]
        fig.add_trace(go.Scatter(x=km.timeline, y=km.upper, line=dict(width=0), showlegend=False,
                                 hoverinfo="skip", line_shape="hv"))
        fig.add_trace(go.Scatter(x=km.timeline, y=km.lower, fill="tonexty", line=dict(width=0),
                                 fillcolor=colour + "22", showlegend=False, hoverinfo="skip",
                                 line_shape="hv"))
        fig.add_trace(go.Scatter(x=km.timeline, y=km.survival, name=f"{label} (n={km.n:,})",
                                 line=dict(color=colour, width=2, shape="hv"),
                                 hovertemplate=f"{label}<br>%{{x:.1f}} years: %{{y:.0%}} still releasing<extra></extra>"))
    fig.update_xaxes(title="Years since first release", range=[0, 20])
    fig.update_yaxes(title="Still releasing", tickformat=".0%", range=[0.3, 1.0])
    return _layout(fig, "Kaplan–Meier: solo-maintained projects go quiet sooner")


def persistence_chart() -> go.Figure:
    t = pd.read_csv(PROCESSED / "dormancy_persistence.csv")
    fig = go.Figure(go.Bar(x=t["bucket"], y=t["p_stays_silent"], marker_color=S1,
                           text=[f"{v:.0%}" for v in t["p_stays_silent"]], textposition="outside",
                           customdata=t["n"],
                           hovertemplate="%{x}: %{y:.0%} still silent 18 months later"
                                         "<br>n = %{customdata:,} observations<extra></extra>"))
    fig.update_yaxes(title="P(still silent 18 months later)", tickformat=".0%", range=[0, 1])
    fig.update_xaxes(title="Already silent for")
    return _layout(fig, "Silence is sticky")


def shap_chart() -> go.Figure:
    sv = pd.read_parquet(PROCESSED / "shap_values.parquet")
    imp = sv.abs().mean().sort_values().tail(12)
    fig = go.Figure(go.Bar(x=imp.values, y=[FEATURE_LABELS[f] for f in imp.index],
                           orientation="h", marker_color=S1,
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_xaxes(title="Mean |SHAP| (log-odds)")
    return _layout(fig, "What the model looks at", margin=dict(l=230, r=16, t=48, b=48))


def ecosystem_chart() -> go.Figure:
    from .warehouse import connect
    with connect(read_only=True) as con:
        df = con.execute("""
            SELECT year(release_time) AS year, COUNT(*) AS releases,
                   COUNT(DISTINCT package) AS active_projects
            FROM int_releases WHERE release_time < '2026-12-01' AND year(release_time) >= 2010
            GROUP BY 1 ORDER BY 1""").df()
    fig = go.Figure(go.Bar(x=df["year"], y=df["active_projects"], marker_color=S1,
                           hovertemplate="%{x}: %{y:,} projects shipped ≥1 release<extra></extra>"))
    fig.update_yaxes(title="Projects releasing that year")
    return _layout(fig, "Projects in today's top 8,000 that shipped a release, by year")


def run() -> None:
    df = pd.read_parquet(PROCESSED / "keystone_scores.parquet")
    metrics = json.loads((REPORTS / "backtest_metrics.json").read_text())
    last = metrics[max(metrics)]
    lgb_m, rule_m = last["lightgbm_calibrated"], last["recency_rule"]

    figs = [risk_matrix(df), survival_chart(), persistence_chart(), shap_chart(), ecosystem_chart()]
    divs = [to_html(f, full_html=False, include_plotlyjs=("inline" if i == 0 else False),
                    config={"displayModeBar": False, "responsive": True})
            for i, f in enumerate(figs)]

    cols = ["kfi_rank", "display_name", "lens", "tier", "kfi", "p_dormant", "impact",
            "transitive_dependents", "downstream_downloads", "team_size", "days_since_last",
            "flag_solo_maintainer", "flag_known_vulns", "flag_cpython_lag", "flag_stdlib_backport",
            "risk_drivers", "summary", "latest_version"]
    rows = df[cols].copy()
    rows["summary"] = rows["summary"].fillna("").str.slice(0, 120)
    rows["p_dormant"] = rows["p_dormant"].round(3)
    rows["impact"] = rows["impact"].round(3)
    rows["days_since_last"] = rows["days_since_last"].round(0).astype(int)
    for c in [c for c in cols if c.startswith("flag_")]:
        rows[c] = rows[c].fillna(False).astype(bool)
    data_json = rows.to_json(orient="records")

    n_rel = int(pd.read_parquet(PROCESSED / "releases.parquet", columns=["package"]).shape[0])
    kpis = [
        (f"{len(df):,}", "projects scored", "top PyPI projects by monthly downloads"),
        (f"{n_rel:,}", "releases analysed", "every upload since 2005"),
        (f"{(df['tier'].isin(['Critical', 'Elevated'])).sum():,}", "Elevated or Critical",
         "KFI ≥ 25"),
        (f"{lgb_m['roc_auc']:.3f}", "out-of-time ROC-AUC",
         f"vs {rule_m['roc_auc']:.3f} for a recency rule"),
        (f"{lgb_m['lift_top10']:.1f}×", "lift in top decile",
         f"{lgb_m['recall_top10']:.0%} of dormancies caught"),
        (f"{df['flag_solo_maintainer'].mean():.0%}", "solo-maintained",
         "single PyPI owner, no organisation"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="v">{v}</div><div class="l">{html.escape(lab)}</div>'
        f'<div class="s">{html.escape(s)}</div></div>' for v, lab, s in kpis)

    page = TEMPLATE.format(
        kpis=kpi_html, risk=divs[0], surv=divs[1], persist=divs[2], shap=divs[3], eco=divs[4],
        data=data_json, cutoff=SETTINGS.data_cutoff.date().isoformat(),
        horizon=SETTINGS.horizon_months)
    DASHBOARD.mkdir(exist_ok=True)
    (DASHBOARD / "index.html").write_text(page, encoding="utf-8")
    log.info("wrote dashboard/index.html (%.1f MB)", len(page) / 1e6)


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Keystone Radar: Python supply-chain fragility</title>
<style>
:root {{ --ink:#191919; --ink2:#666; --grid:#e7e7e7; --plane:#f9f9f9; --s1:#257de0;
        --crit:#dc3c3d; --elev:#f18a59; --watch:#fbb315; --low:#0aac23; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; font-family: system-ui,-apple-system,"Segoe UI",sans-serif; color:var(--ink);
       background:var(--plane); }}
header {{ padding:28px 32px 8px; max-width:1280px; margin:auto; }}
h1 {{ margin:0 0 6px; font-size:26px; }}
header p {{ margin:0; color:var(--ink2); max-width:900px; line-height:1.5; }}
main {{ max-width:1280px; margin:auto; padding:16px 32px 48px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin-bottom:16px; }}
.kpi {{ background:#fff; border:1px solid rgba(11,11,11,.08); border-radius:10px; padding:14px 16px; }}
.kpi .v {{ font-size:26px; font-weight:650; }}
.kpi .l {{ font-size:13px; font-weight:600; margin-top:2px; }}
.kpi .s {{ font-size:12px; color:var(--ink2); margin-top:2px; }}
.card {{ background:#fff; border:1px solid rgba(11,11,11,.08); border-radius:10px; padding:12px 14px; margin-bottom:16px; }}
.grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
@media (max-width:900px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
.note {{ color:var(--ink2); font-size:13px; line-height:1.5; margin:4px 2px 0; }}
.filters {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin:4px 0 12px; }}
.filters input, .filters select {{ font:inherit; font-size:14px; padding:7px 10px; border:1px solid #c2c2c2;
       border-radius:8px; background:#fff; }}
.filters input {{ min-width:260px; }}
.tblwrap {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th {{ text-align:left; color:var(--ink2); font-weight:600; border-bottom:1px solid #c2c2c2; padding:8px 6px;
     cursor:pointer; white-space:nowrap; user-select:none; }}
td {{ border-bottom:1px solid var(--grid); padding:7px 6px; vertical-align:top; }}
td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
tr:hover td {{ background:#f4f8fe; }}
.pill {{ display:inline-flex; align-items:center; gap:5px; font-size:12px; font-weight:600; }}
.dot {{ width:9px; height:9px; border-radius:50%; display:inline-block; }}
.flag {{ display:inline-block; font-size:11px; padding:1px 6px; border-radius:6px; background:#eef2f7;
        color:#333; margin:0 3px 3px 0; white-space:nowrap; }}
.drivers {{ color:var(--ink2); font-size:12px; max-width:360px; }}
.name {{ font-weight:600; }}
.name small {{ display:block; font-weight:400; color:var(--ink2); max-width:300px; }}
#count {{ color:var(--ink2); font-size:13px; }}
footer {{ color:var(--ink2); font-size:12px; text-align:center; padding:12px 0 32px; }}
</style></head>
<body>
<header>
  <h1>Keystone Radar</h1>
  <p>Which parts of the Python ecosystem are quietly becoming single points of failure?
  Each project's <b>Keystone Fragility Index</b> (KFI, 0–100) is
  <b>likelihood × impact</b>: the probability that it ships nothing in the next {horizon} months,
  times how much of PyPI depends on it. Data as of {cutoff}.</p>
</header>
<main>
  <div class="kpis">{kpis}</div>
  <div class="card">{risk}</div>

  <div class="card">
    <h2 style="font-size:16px;margin:4px 2px 10px">Watchlist</h2>
    <div class="filters">
      <input id="q" type="search" placeholder="Search a project, e.g. requests, six, jmespath" aria-label="Search projects">
      <select id="lens" aria-label="Lens"><option value="">All lenses</option>
        <option>Early warning</option><option>Legacy exposure</option></select>
      <select id="tier" aria-label="Tier"><option value="">All tiers</option>
        <option>Critical</option><option>Elevated</option><option>Watch</option><option>Low</option></select>
      <select id="flag" aria-label="Flag"><option value="">Any flags</option>
        <option value="flag_solo_maintainer">Solo maintainer</option>
        <option value="flag_known_vulns">Known vulnerabilities</option>
        <option value="flag_cpython_lag">Lagging CPython wheels</option>
        <option value="flag_stdlib_backport">Std-lib backport (removable)</option></select>
      <span id="count"></span>
    </div>
    <div class="tblwrap"><table id="tbl"><thead><tr>
      <th data-k="kfi_rank">#</th><th data-k="display_name">Project</th><th data-k="tier">Tier</th>
      <th data-k="kfi" class="num">KFI</th><th data-k="p_dormant" class="num">P(dormant)</th>
      <th data-k="transitive_dependents" class="num">Dependents</th>
      <th data-k="days_since_last" class="num">Days silent</th><th>Flags</th><th>Why (top drivers)</th>
    </tr></thead><tbody></tbody></table></div>
    <button id="more" style="margin:10px 0 0;font:inherit;font-size:13px;padding:6px 12px;border:1px solid #c2c2c2;border-radius:8px;background:#fff;cursor:pointer">Show 25 more</button>
    <p class="note"><b>Early warning</b> = released in the last 12 months; likelihood from a calibrated
    LightGBM model. <b>Legacy exposure</b> = already silent for over a year; likelihood is the
    historical rate at which projects silent that long stay silent. Dormant is not the same as broken:
    many small, finished libraries are fine. The KFI tells you where to look, not what to conclude.</p>
  </div>

  <div class="grid2">
    <div class="card">{surv}</div>
    <div class="card">{persist}</div>
  </div>
  <div class="grid2">
    <div class="card">{shap}</div>
    <div class="card">{eco}</div>
  </div>
</main>
<footer>Keystone: open data from the PyPI JSON API and hugovk/top-pypi-packages. Built with Python, DuckDB, LightGBM, SHAP, NetworkX and Plotly.</footer>
<script>
const DATA = {data};
const TC = {{Critical:"var(--crit)",Elevated:"var(--elev)",Watch:"var(--watch)",Low:"var(--low)"}};
const FL = {{flag_solo_maintainer:"solo maintainer",flag_known_vulns:"known vulns",
            flag_cpython_lag:"CPython lag",flag_stdlib_backport:"std-lib backport"}};
const TIER = {{Critical:3,Elevated:2,Watch:1,Low:0}};
const val = (r, k) => k === "tier" ? TIER[r.tier] : k === "display_name" ? r.display_name.toLowerCase() : r[k];
let sortK = "kfi_rank", asc = true, limit = 25;
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));
function render() {{
  const q = document.getElementById("q").value.trim().toLowerCase();
  const lens = document.getElementById("lens").value, tier = document.getElementById("tier").value,
        flag = document.getElementById("flag").value;
  let rows = DATA.filter(r => (!q || r.display_name.toLowerCase().includes(q) || (r.summary||"").toLowerCase().includes(q))
    && (!lens || r.lens === lens) && (!tier || r.tier === tier) && (!flag || r[flag]));
  rows.sort((a, b) => (val(a, sortK) > val(b, sortK) ? 1 : val(a, sortK) < val(b, sortK) ? -1 : 0) * (asc ? 1 : -1));
  document.getElementById("count").textContent = rows.length.toLocaleString() + " projects";
  document.getElementById("more").style.display = rows.length > limit ? "" : "none";
  document.querySelector("#tbl tbody").innerHTML = rows.slice(0, limit).map(r => `<tr>
    <td class="num">${{r.kfi_rank}}</td>
    <td class="name">${{esc(r.display_name)}} <span class="flag">${{esc(r.latest_version)}}</span><small>${{esc(r.summary)}}</small></td>
    <td><span class="pill"><span class="dot" style="background:${{TC[r.tier]}}"></span>${{r.tier}}</span></td>
    <td class="num"><b>${{r.kfi.toFixed(1)}}</b></td>
    <td class="num">${{(r.p_dormant*100).toFixed(0)}}%</td>
    <td class="num">${{r.transitive_dependents.toLocaleString()}}</td>
    <td class="num">${{r.days_since_last.toLocaleString()}}</td>
    <td>${{Object.keys(FL).filter(k => r[k]).map(k => `<span class="flag">${{FL[k]}}</span>`).join("")}}</td>
    <td class="drivers">${{esc(r.risk_drivers)}}</td></tr>`).join("");
}}
document.querySelectorAll("th[data-k]").forEach(th => th.addEventListener("click", () => {{
  const k = th.dataset.k; asc = sortK === k ? !asc : (k === "kfi_rank" || k === "display_name");
  sortK = k; render(); }}));
["q","lens","tier","flag"].forEach(id => document.getElementById(id).addEventListener("input", () => {{ limit = 25; render(); }}));
document.getElementById("more").addEventListener("click", () => {{ limit += 25; render(); }});
render();
</script>
</body></html>
"""


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
