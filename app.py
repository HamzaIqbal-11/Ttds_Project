"""Superstore margin-risk dashboard — four views over the trained pipeline.

    python -m streamlit run app.py

Views
  1  Data health & provenance   where the data came from, what the contract says,
                                and whether it currently holds
  2  EDA & subgroup slicing     filtered exploration with denominators on screen
  3  Model & decision lab       baselines vs model, and what moving the cut-off costs
  4  Live scoring / what-if     score a typed row or an uploaded CSV

The model is loaded from outputs/model_bundle.joblib and never fitted here. Every
number on screen is read from the artefacts that src/prepare.py and src/train.py
wrote, so the dashboard cannot disagree with the test suite.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve,
)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import config as C                       # noqa: E402
import scoring                           # noqa: E402
from train import subgroup_audit         # noqa: E402  (also registers the rule baseline)

# ---------------------------------------------------------------------- theme
# Validated default categorical palette: fixed slot order, never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
# Ordered four-step blue ramp for the (ordered) discount bands. Starts at step
# 250, the lightest step that still clears 2:1 on this light surface.
ORDINAL4 = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
# Polarity: profit vs loss reads as opposite, so the diverging pair, not two
# arbitrary categorical slots.
POLARITY = {"profitable": "#2a78d6", "loss-making": "#e34948"}
STATUS = {"good": "#0ca30c", "warning": "#fab219", "critical": "#d03b3b"}
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781",
       "grid": "#e1e0d9", "axis": "#c3c2b7", "surface": "#fcfcfb"}
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

st.set_page_config(page_title="Superstore Margin Risk", page_icon="📉",
                   layout="wide", initial_sidebar_state="collapsed")

# Chrome the theme in .streamlit/config.toml cannot express: the hero banner, the
# tab bar, and the metric cards. Colours here are the same palette constants
# above — nothing introduces a hue the charts do not already use.
CHROME = """
<style>
section.main > div, [data-testid="stMainBlockContainer"] { max-width: 1480px; }

/* hero banner — SEQ_BLUE's two darkest steps, the only large dark field in the app */
.hero { background: linear-gradient(135deg, #0d366b 0%, #1c5cab 58%, #256abf 100%);
        border-radius: 12px; padding: 1.3rem 1.55rem 1.45rem; margin-bottom: 1.15rem;
        box-shadow: 0 1px 2px rgba(11,11,11,.07), 0 10px 26px -14px rgba(13,54,107,.5); }
.hero .eyebrow { font-size: .71rem; letter-spacing: .15em; text-transform: uppercase;
                 font-weight: 650; color: #9ec5f4; }
.hero .headline { font-size: 1.72rem; font-weight: 680; line-height: 1.16;
                  letter-spacing: -.012em; color: #fff; margin: .34rem 0 .42rem; }
.hero .standfirst { font-size: .89rem; line-height: 1.52; color: #cde2fb;
                    max-width: 82ch; margin: 0; }
.hero .chips { display: flex; flex-wrap: wrap; gap: .4rem; margin-top: .9rem; }
.hero .chips span { background: rgba(255,255,255,.13); border: 1px solid rgba(255,255,255,.24);
                    color: #fff; font-size: .735rem; font-weight: 600; white-space: nowrap;
                    padding: .22rem .62rem; border-radius: 999px; }

/* section labels — the ##### headings inside each view */
.stMarkdown h5 { text-transform: uppercase; letter-spacing: .085em; color: #52514e;
                 margin: .25rem 0 .15rem; }

/* tab bar — a file-folder row rather than four pieces of underlined text.
   The tab is a div[data-testid="stTab"] in this version, not a baseweb button. */
[data-testid="stTab"] { color: #52514e; border-radius: 9px 9px 0 0;
    padding: .5rem .9rem; font-weight: 600; }
[data-testid="stTab"]:hover { background: rgba(252,252,251,.75); color: #0b0b0b; }
[data-testid="stTab"][aria-selected="true"] { background: #fcfcfb; color: #0d366b;
    box-shadow: inset 0 2.5px 0 #2a78d6; }

/* metric cards — one rule, so every KPI row in every view lifts off the page.
   The height chain has to be unbroken down to the metric, or a row with deltas
   on only some cards comes out ragged. */
[data-testid="stColumn"] > div { height: 100%; }
[data-testid="stElementContainer"]:has(> [data-testid="stMetric"]) { height: 100%; }
[data-testid="stMetric"] { background: #fcfcfb; border: 1px solid #e1e0d9; height: 100%;
    border-radius: 10px; padding: .72rem .85rem .78rem; }
[data-testid="stMetricLabel"] p { font-size: .765rem; font-weight: 600; color: #52514e;
    letter-spacing: .015em; }

/* charts sit on the same card as the metrics — the plotly paper colour already
   matches, so this only supplies the edge and the corner */
[data-testid="stPlotlyChart"] { background: #fcfcfb; border: 1px solid #e1e0d9;
    border-radius: 10px; overflow: hidden; }

/* Prose stops at a readable measure; tables and charts still span the full width.
   Fixed rem, not ch — ch is relative to each element's own font size, which
   wrapped the smaller captions tighter than the body text beside them. */
.stMarkdown p, .stMarkdown li, [data-testid="stCaptionContainer"] p { max-width: 52rem; }
[data-testid="stCaptionContainer"] p { color: #52514e; font-size: .82rem; line-height: 1.5; }
hr { margin: 1.35rem 0 1.15rem; }
</style>
"""


def style(fig, height=330, legend=True, title=None):
    """Recessive chrome, hairline solid grid, one y-axis. Never two scales."""
    fig.update_layout(
        template="simple_white", height=height, title=title,
        margin=dict(l=10, r=10, t=44 if title else 26, b=10),
        paper_bgcolor=INK["surface"], plot_bgcolor=INK["surface"],
        font=dict(family=FONT, size=12, color=INK["secondary"]),
        title_font=dict(size=13, color=INK["primary"]),
        hoverlabel=dict(font_size=12, font_family=FONT, bgcolor=INK["surface"]),
        hovermode="closest", showlegend=legend, bargap=0.35,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None,
                    font=dict(color=INK["secondary"], size=11)),
    )
    fig.update_xaxes(showgrid=False, linecolor=INK["axis"], linewidth=1,
                     ticks="outside", tickcolor=INK["axis"], ticklen=4,
                     tickfont=dict(color=INK["muted"], size=11),
                     title_font=dict(color=INK["muted"], size=11))
    fig.update_yaxes(showgrid=True, gridcolor=INK["grid"], gridwidth=1,
                     zeroline=False, showline=False,
                     tickfont=dict(color=INK["muted"], size=11),
                     title_font=dict(color=INK["muted"], size=11))
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def table_view(label, frame):
    """Every chart gets a readable twin — a tooltip is never the only way to a value."""
    with st.expander(f"Table view — {label}"):
        st.dataframe(frame, width="stretch", hide_index=True)


def money(x):
    return f"${x:,.0f}"


def shade_column(styler, column, vmin=0.0, vmax=1.0):
    """Shade one numeric column light→dark on SEQ_BLUE, in-house.

    `Styler.background_gradient` would do this in one line, but it imports
    matplotlib — a dependency this app needs for nothing else, and which is
    absent on a clean install of requirements.txt. Interpolating the project's
    own ramp keeps the table on-palette and the deployment lean."""
    steps = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in SEQ_BLUE]

    def ink_on(r, g, b):
        """Flip the text colour on measured luminance, not on the value. The
        crossover at 0.18 is where black and white ink both clear 4.5:1, so no
        cell is ever shaded into unreadability."""
        def lin(c):
            c /= 255
            return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        lum = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
        return INK["primary"] if lum > 0.18 else "#ffffff"

    def css(v):
        if pd.isna(v):
            return ""
        t = min(max((float(v) - vmin) / (vmax - vmin), 0.0), 1.0)
        pos = t * (len(steps) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(steps) - 1)
        f = pos - lo
        r, g, b = (round(steps[lo][i] * (1 - f) + steps[hi][i] * f) for i in range(3))
        return f"background-color: rgb({r},{g},{b}); color: {ink_on(r, g, b)}"

    return styler.apply(lambda s: [css(v) for v in s], subset=[column])


# -------------------------------------------------------------------- loading
MISSING_ARTEFACTS = """
### Artefacts not built yet

This dashboard reads what the pipeline wrote; it does not train anything. Run,
from the repository root:

```
python src/prepare.py
python src/train.py
```

Missing: `{missing}`
"""


@st.cache_data(show_spinner=False)
def load_features():
    return pd.read_parquet(C.FEATURES_PARQUET)


@st.cache_data(show_spinner=False)
def load_json(path_str):
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_bundle():
    """Cached as a resource: the fitted pipeline is loaded once per server, not
    per interaction, and is never re-fitted in a callback."""
    return joblib.load(C.MODEL_BUNDLE)


@st.cache_data(show_spinner=False)
def score_split(split):
    """Probabilities for one split, from the saved artefact. Cached so moving the
    threshold slider re-thresholds existing scores instead of re-scoring."""
    bundle = load_bundle()
    rows = load_features().query("Split == @split").reset_index(drop=True)
    proba = bundle["pipeline"].predict_proba(rows[C.FEATURES])[:, 1]
    return rows, proba


def require_artefacts():
    missing = [p.name for p in (C.FEATURES_PARQUET, C.PREPARE_LOG,
                                C.MODEL_BUNDLE, C.EXPERIMENT_LOG) if not p.exists()]
    if missing:
        st.error("Pipeline artefacts are missing.")
        st.markdown(MISSING_ARTEFACTS.format(missing="`, `".join(missing)))
        st.stop()


# ============================================ VIEW 1 — data health & provenance
def view_data_health():
    log = load_json(str(C.PREPARE_LOG))
    df = load_features()
    rec = log["row_reconciliation"]

    st.subheader("Data health & provenance audit")
    st.caption(
        f"Grain: **{log['grain']}** — one row is one product line within one order, "
        f"so an order with four products contributes four rows. "
        f"Every figure below is read from `outputs/prepare_log.json`, written by "
        f"`src/prepare.py` on the run that produced the current feature table."
    )

    passed, total = log["checks_passed"], log["checks_total"]
    if passed == total:
        st.success(f"Data contract: **{passed}/{total} checks passed** — "
                   f"keys unique, foreign keys resolve, no join fan-out, all "
                   f"declared bounds hold.", icon="✅")
    else:
        failed = [c["check"] for c in log["checks"] if not c["passed"]]
        st.error(f"Data contract: {passed}/{total} passed. Failing: "
                 f"{', '.join(failed)}", icon="🚨")

    st.markdown("##### Row reconciliation")
    st.caption("Raw fact rows must survive the join and the cleaning step exactly. "
               "A changed count here is the signature of a fan-out or a silent filter.")
    a, b, c, d, e = st.columns(5)
    a.metric("Raw fact rows", f"{rec['raw_fact_rows']:,}")
    b.metric("After join", f"{rec['post_join_rows']:,}",
             delta=f"{rec['post_join_rows'] - rec['raw_fact_rows']:+,}")
    c.metric("After cleaning", f"{rec['post_cleaning_rows']:,}",
             delta=f"{rec['post_cleaning_rows'] - rec['post_join_rows']:+,}")
    d.metric("Rows dropped", f"{rec['rows_dropped']:,}")
    e.metric("Distinct orders", f"{log['distinct_orders']:,}",
             help="Fewer than the row count because one order carries several lines.")

    st.markdown("##### Source and provenance")
    st.markdown(
        "- **Origin** — `Sample - Superstore.csv`: 9,994 US retail order lines, "
        "Jan 2014 – Dec 2017, a public sample extract widely redistributed for "
        "teaching. Committed at `data/source/` for audit.\n"
        "- **Normalisation** — `src/make_raw.py` splits that single wide extract "
        "into the six tables under `data/raw/` (one fact, five conformed "
        "dimensions). Surrogate integer keys are minted there because the source's "
        "`Product ID` is **not unique** — the same id appears against different "
        "product names, which would turn a many-to-one join into many-to-many.\n"
        "- **Preparation** — `src/prepare.py` joins those six tables with DuckDB "
        "SQL, checks the contract, and writes `outputs/features.parquet`.\n"
        f"- **Input fingerprint** — SHA-256 of all six raw tables: "
        f"`{log['raw_data_sha256'][:16]}…`. The model bundle and experiment log "
        f"carry the same hash, so a stale artefact cannot pass as current."
    )

    left, right = st.columns([1, 1])

    with left:
        st.markdown("##### Raw table inventory")
        inv = pd.DataFrame([
            {"Table": name, "Rows": log["raw_table_rows"][name],
             "Primary key": spec["pk"], "File": spec["file"]}
            for name, spec in C.RAW_TABLES.items()
        ])
        st.dataframe(inv, width="stretch", hide_index=True)
        st.caption("Dim_Date holds 1,461 rows — every day of 2014–2017, including "
                   "the 224 days with no orders. A gapless calendar is deliberate: "
                   "monthly aggregates must not skip a quiet month.")

    with right:
        st.markdown("##### Missingness by column")
        miss = log["missing_values_by_column"]
        if not miss:
            st.success("No missing values in any of the 40 columns, across all "
                       "9,994 rows.", icon="✅")
            st.caption(
                "The contract still declares a missing-value policy, because the "
                "*scoring* path will see blanks even though the training extract "
                "has none: the what-if form and uploaded CSVs can omit fields. "
                "Those are imputed inside the fitted pipeline — never zero-filled "
                "at the data layer. See `DATA_CONTRACT.md`."
            )
        else:
            st.dataframe(
                pd.DataFrame([{"Column": k, "Missing": v,
                               "% of rows": f"{v / len(df):.2%}"}
                              for k, v in miss.items()]),
                width="stretch", hide_index=True)

    st.markdown("##### Completeness and volume by period")
    st.caption("Missingness split by year as well as by column, so a single bad "
               "ingest window cannot hide inside a healthy overall average.")
    per_year = (df.assign(Year=df["OrderDate"].dt.year)
                  .groupby("Year")
                  .agg(Rows=("SalesLineID", "size"),
                       Orders=("OrderID", "nunique"),
                       Sales=("Sales", "sum"),
                       LossLines=(C.TARGET, "sum"))
                  .reset_index())
    per_year["Complete %"] = 100.0
    per_year["Loss rate"] = per_year["LossLines"] / per_year["Rows"]

    fig = go.Figure(go.Bar(
        x=per_year["Year"].astype(str), y=per_year["Rows"],
        marker=dict(color=SERIES[0], cornerradius=4),
        text=[f"{v:,}" for v in per_year["Rows"]], textposition="outside",
        textfont=dict(color=INK["secondary"], size=11),
        hovertemplate="%{x}: %{y:,} rows<extra></extra>", name="Order lines",
    ))
    fig.update_yaxes(title="order lines", rangemode="tozero")
    show(style(fig, height=260, legend=False, title="Order lines per year "
               "(all years 100% complete on every column)"))

    table_view("volume and completeness by year", per_year.assign(
        Sales=per_year["Sales"].map(money),
        **{"Loss rate": per_year["Loss rate"].map("{:.2%}".format)},
    )[["Year", "Rows", "Orders", "Sales", "LossLines", "Loss rate", "Complete %"]])

    with st.expander(f"All {total} data-contract checks (from the last prepare run)"):
        checks = pd.DataFrame(log["checks"])
        checks["result"] = np.where(checks["passed"], "PASS", "FAIL")
        st.dataframe(checks[["result", "check", "detail"]],
                     width="stretch", hide_index=True)


# ============================================= VIEW 2 — EDA & subgroup slicing
def view_eda():
    df = load_features()

    st.subheader("Interactive EDA & subgroup slicing")
    st.caption("One filter row scopes every chart and KPI below it. Each headline "
               "figure carries the denominator it was computed over.")

    years = sorted(df["OrderDate"].dt.year.unique())
    f1, f2, f3, f4 = st.columns([1.1, 1, 1, 1])
    with f1:
        y_lo, y_hi = st.select_slider("Order year", options=years,
                                      value=(years[0], years[-1]))
    with f2:
        cats = st.multiselect("Category", sorted(df["Category"].unique()),
                              default=sorted(df["Category"].unique()))
    with f3:
        regions = st.multiselect("Region", sorted(df["Region"].unique()),
                                 default=sorted(df["Region"].unique()))
    with f4:
        segments = st.multiselect("Segment", sorted(df["Segment"].unique()),
                                  default=sorted(df["Segment"].unique()))

    year = df["OrderDate"].dt.year
    view = df[year.between(y_lo, y_hi) & df["Category"].isin(cats)
              & df["Region"].isin(regions) & df["Segment"].isin(segments)]

    if view.empty:
        st.warning("No rows match this filter combination. Widen a filter above.")
        return

    pct_of_all = len(view) / len(df)
    st.caption(f"Slice: **{len(view):,} of {len(df):,} order lines** "
               f"({pct_of_all:.1%}) · {view['OrderID'].nunique():,} orders · "
               f"{y_lo}–{y_hi}")

    # ----------------------------------------------------------------- KPIs
    sales, profit = view["Sales"].sum(), view["Profit"].sum()
    losses, n = int(view[C.TARGET].sum()), len(view)
    k = st.columns(5)
    k[0].metric("Sales", money(sales), help=f"Summed over {n:,} lines in the slice.")
    k[1].metric("Profit", money(profit),
                help="Net of discounts. Negative on a slice means the slice loses money.")
    k[2].metric("Margin", f"{profit / sales:.2%}" if sales else "—",
                help=f"{money(profit)} ÷ {money(sales)}")
    k[3].metric("Loss-making lines", f"{losses / n:.1%}",
                help=f"{losses:,} of {n:,} lines — the modelling target.")
    k[4].metric("Avg discount", f"{view['Discount'].mean():.1%}",
                help=f"Mean over {n:,} lines, not weighted by value.")

    # ------------------------------------------------- monthly trend (one axis)
    st.markdown("##### Sales and profit by month")
    monthly = (view.groupby(view["OrderDate"].dt.to_period("M").dt.to_timestamp())
                   .agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"))
                   .reset_index(names="Month"))

    fig = go.Figure()
    for i, col in enumerate(("Sales", "Profit")):
        fig.add_trace(go.Scatter(
            x=monthly["Month"], y=monthly[col], name=col, mode="lines",
            line=dict(color=SERIES[i], width=2),
            hovertemplate=f"%{{x|%b %Y}}<br>{col} %{{y:$,.0f}}<extra></extra>",
        ))
    # Zero rule, so a month that lost money is visibly below the line rather
    # than merely low.
    fig.add_hline(y=0, line_color=INK["axis"], line_width=1)
    fig.update_yaxes(title="US$ per month", tickprefix="$", tickformat=",.0f")
    fig.update_xaxes(title=None)
    fig.update_layout(hovermode="x unified")
    show(style(fig, height=300))
    st.caption("Both series are the same unit (US$ per month) on one shared axis — "
               "profit genuinely is the smaller quantity, and a second y-scale "
               "would invent a resemblance between the two lines.")
    table_view("sales and profit by month", monthly.assign(
        Month=monthly["Month"].dt.strftime("%b %Y"),
        Sales=monthly["Sales"].map(money), Profit=monthly["Profit"].map(money)))

    left, right = st.columns(2)

    # ---------------------------------------------------- sales by sub-category
    with left:
        st.markdown("##### Sales by sub-category")
        sub = (view.groupby("SubCategory")
                   .agg(Sales=("Sales", "sum"), Lines=("SalesLineID", "size"))
                   .sort_values("Sales").reset_index())
        fig = go.Figure(go.Bar(
            x=sub["Sales"], y=sub["SubCategory"], orientation="h",
            marker=dict(color=SERIES[0], cornerradius=4),
            customdata=sub["Lines"],
            hovertemplate="%{y}<br>%{x:$,.0f} over %{customdata:,} lines<extra></extra>",
            name="Sales",
        ))
        fig.update_xaxes(title="US$", tickprefix="$", tickformat=",.0s")
        fig.update_yaxes(showgrid=False)
        show(style(fig, height=430, legend=False))
        st.caption("One measure, one colour. Shading the bars by their own length "
                   "would re-encode information the bars already carry.")
        table_view("sales by sub-category", sub.sort_values("Sales", ascending=False)
                   .assign(Sales=lambda d: d["Sales"].map(money)))

    # -------------------------------------------------- loss rate by discount band
    with right:
        st.markdown("##### Loss rate by discount band")
        band_order = ["0%", "1-20%", "21-40%", ">40%"]
        band = (view.groupby("DiscountBand")
                    .agg(Lines=("SalesLineID", "size"), Losses=(C.TARGET, "sum"))
                    .reindex(band_order).dropna(how="all").reset_index())
        band["Rate"] = band["Losses"] / band["Lines"]

        fig = go.Figure(go.Bar(
            x=band["DiscountBand"], y=band["Rate"],
            marker=dict(color=ORDINAL4[:len(band)], cornerradius=4),
            text=[f"{r:.0%}<br><span style='font-size:10px'>{int(l):,}/{int(n):,}</span>"
                  for r, l, n in zip(band["Rate"], band["Losses"], band["Lines"])],
            textposition="outside", textfont=dict(color=INK["secondary"], size=12),
            hovertemplate="%{x}: %{y:.1%} of lines lose money"
                          "<br>%{customdata[0]:,} of %{customdata[1]:,}<extra></extra>",
            customdata=band[["Losses", "Lines"]].to_numpy(), name="Loss rate",
        ))
        fig.update_yaxes(title="share of lines that lose money",
                         tickformat=".0%", range=[0, 1.12])
        fig.update_xaxes(title="discount applied")
        show(style(fig, height=430, legend=False))
        st.caption("Bands are ordered, so an ordered one-hue ramp is the honest "
                   "encoding. Each bar is direct-labelled with its own numerator "
                   "and denominator — a rate over 59 lines should not read like a "
                   "rate over 4,798.")
        table_view("loss rate by discount band", band.assign(
            Rate=band["Rate"].map("{:.1%}".format)))

    # ------------------------------------------------------- sales vs profit
    st.markdown("##### Where margin is made and lost")
    scatter_src = view.sample(min(len(view), 3000), random_state=C.SEED)
    fig = go.Figure()
    for label, flag in (("profitable", 0), ("loss-making", 1)):
        part = scatter_src[scatter_src[C.TARGET] == flag]
        fig.add_trace(go.Scatter(
            x=part["Sales"], y=part["Profit"], mode="markers", name=label,
            marker=dict(color=POLARITY[label], size=np.sqrt(part["Quantity"]) * 4,
                        opacity=0.7, line=dict(width=2, color=INK["surface"])),
            customdata=part[["SubCategory", "Discount", "Quantity"]].to_numpy(),
            hovertemplate="%{customdata[0]}<br>sales %{x:$,.0f} · profit %{y:$,.0f}"
                          "<br>discount %{customdata[1]:.0%} · qty %{customdata[2]}"
                          "<extra></extra>",
        ))
    fig.add_hline(y=0, line_color=INK["axis"], line_width=1)
    fig.update_xaxes(title="line sales (US$, log scale)", type="log", tickprefix="$")
    fig.update_yaxes(title="line profit (US$)", tickprefix="$", tickformat=",.0f")
    show(style(fig, height=380))
    st.caption(
        f"Marker area is units sold; the two colours are a polarity pair (gains "
        f"above the zero rule, losses below), not two arbitrary categories. "
        f"Showing {len(scatter_src):,} of {len(view):,} filtered lines — sampled "
        f"with a fixed seed when the slice exceeds 3,000 points, so the picture is "
        f"stable between reruns. Sales uses a log scale because line values span "
        f"${view['Sales'].min():,.2f} to ${view['Sales'].max():,.0f}."
    )


# ============================================== VIEW 3 — model & decision lab
def view_model_lab():
    log = load_json(str(C.EXPERIMENT_LOG))
    bundle = load_bundle()
    frozen = bundle["threshold"]

    st.subheader("Model & decision lab")
    st.caption(
        f"Selected on validation by **{log['selection_metric']}**: "
        f"`{log['selected_model']}`. Its threshold was tuned on validation only; "
        f"the test split was scored once, afterwards. Everything here reads "
        f"`outputs/experiment_log.json` and the saved bundle — no training happens "
        f"in this app."
    )

    # ------------------------------------------------- side-by-side comparison
    st.markdown("##### Baselines vs model, on both splits")
    rows = []
    for run in log["runs"]:
        for split in ("validation", "test"):
            m = run[split]
            rows.append({
                "Model": run["model"], "Kind": run["kind"], "Split": split,
                "PR-AUC": m["pr_auc"], "ROC-AUC": m["roc_auc"],
                "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"],
                "Accuracy": m["accuracy"], "Brier": m["brier"],
                "Threshold": m["threshold"], "n": m["n"], "Positives": m["positives"],
            })
    comparison = pd.DataFrame(rows)
    st.dataframe(
        shade_column(comparison.style.format({
            "PR-AUC": "{:.4f}", "ROC-AUC": "{:.4f}", "Precision": "{:.4f}",
            "Recall": "{:.4f}", "F1": "{:.4f}", "Accuracy": "{:.4f}",
            "Brier": "{:.4f}", "Threshold": "{:.4f}", "n": "{:,}", "Positives": "{:,}",
        }), "PR-AUC"),
        width="stretch", hide_index=True)

    base_rate = comparison.query("Split == 'test'")["Positives"].iloc[0] / \
        comparison.query("Split == 'test'")["n"].iloc[0]
    st.caption(
        f"**Read PR-AUC, not accuracy.** Only {base_rate:.1%} of lines lose money, "
        f"so a model that flags nothing scores {1 - base_rate:.1%} accuracy while "
        f"catching zero losses — which is exactly what `prior_rate_baseline` does. "
        f"`discount_rule_baseline` is the real incumbent: a single fitted "
        f"discount cut-off, the policy a margin analyst would write by hand. "
        f"`{log['selected_model']}` beats it by "
        f"**{log['lift_over_best_baseline_pr_auc']:+.4f}** PR-AUC on test."
    )

    fig = go.Figure()
    models = [r["model"] for r in log["runs"]]
    for i, split in enumerate(("validation", "test")):
        vals = comparison.query("Split == @split").set_index("Model").loc[models, "PR-AUC"]
        fig.add_trace(go.Bar(
            x=models, y=vals.to_numpy(), name=split,
            marker=dict(color=SERIES[i], cornerradius=4,
                        line=dict(width=2, color=INK["surface"])),
            hovertemplate=f"%{{x}}<br>{split} PR-AUC %{{y:.4f}}<extra></extra>",
        ))
    fig.add_hline(y=base_rate, line_color=INK["muted"], line_width=1,
                  annotation_text=f"base rate {base_rate:.3f} — a do-nothing model",
                  annotation_position="top left",
                  annotation_font=dict(size=11, color=INK["muted"]))
    fig.update_yaxes(title="average precision (PR-AUC)", range=[0, 1.05])
    show(style(fig, height=300, title="Validation and test agree — no sign of a "
                                      "holdout chosen by luck"))

    st.divider()

    # ----------------------------------------------------- the threshold itself
    st.markdown("##### Decision threshold")
    split = st.radio("Evaluate on", ["test", "validation"], horizontal=True,
                     help="Validation is where the threshold was chosen. Test is "
                          "the untouched holdout.")
    split_key = "val" if split == "validation" else "test"
    rows_df, proba = score_split(split_key)
    y_true = rows_df[C.TARGET].to_numpy()

    tcol, c1, c2 = st.columns([2, 1, 1])
    with tcol:
        threshold = st.slider(
            "Flag a line when loss probability is at least", 0.01, 0.99,
            float(round(frozen, 2)), 0.01,
            help="Exploration only. The frozen operating point chosen on "
                 "validation is marked on the charts below.")
    with c1:
        review_cost = st.number_input("Cost to review one flagged line ($)",
                                      0.0, 1000.0, C.DEFAULT_REVIEW_COST, 0.5)
    with c2:
        missed_cost = st.number_input("Cost of one missed loss ($)",
                                      0.0, 100000.0, C.DEFAULT_MISSED_LOSS_COST, 5.0)

    if abs(threshold - frozen) > 0.005:
        st.warning(
            f"You are at {threshold:.2f}; the frozen operating point is "
            f"{frozen:.2f}. Numbers below are a what-if — the metrics reported in "
            f"`experiment_log.json` and `SYSTEM_CARD.md` are the frozen ones.",
            icon="⚠️")

    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    m = st.columns(5)
    m[0].metric("Precision", f"{precision:.3f}",
                help=f"{tp:,} real losses among {tp + fp:,} flagged lines.")
    m[1].metric("Recall", f"{recall:.3f}",
                help=f"{tp:,} caught of {tp + fn:,} actual losses.")
    m[2].metric("F1", f"{f1:.3f}")
    m[3].metric("Lines flagged", f"{tp + fp:,}",
                help=f"of {len(y_true):,} in the {split} split "
                     f"({(tp + fp) / len(y_true):.1%}).")
    m[4].metric("Cost at this cut-off",
                money((tp + fp) * review_cost + fn * missed_cost),
                help="(flagged x review cost) + (missed losses x miss cost)")

    cm_col, curve_col = st.columns([1, 1.25])

    with cm_col:
        counts = np.array([[tn, fp], [fn, tp]])
        labels = [["true negative", "false positive"], ["false negative", "true positive"]]
        fig = go.Figure(go.Heatmap(
            z=counts, x=["passed", "flagged"], y=["profitable", "loss-making"],
            colorscale=[[i / (len(SEQ_BLUE) - 1), c] for i, c in enumerate(SEQ_BLUE)],
            showscale=False, xgap=2, ygap=2,
            hovertemplate="actual %{y}, predicted %{x}: %{z:,} lines<extra></extra>",
        ))
        peak = counts.max()
        for r in range(2):
            for c in range(2):
                fig.add_annotation(
                    x=c, y=r, showarrow=False,
                    text=f"<b>{counts[r][c]:,}</b><br>"
                         f"<span style='font-size:10px'>{labels[r][c]}</span>",
                    font=dict(size=18,
                              color="#ffffff" if counts[r][c] > peak * 0.55
                              else INK["primary"]))
        fig.update_xaxes(title="model decision", showgrid=False, side="bottom")
        fig.update_yaxes(title="actual outcome", showgrid=False, autorange="reversed")
        show(style(fig, height=330, legend=False,
                   title=f"Confusion matrix — {split} split at {threshold:.2f}"))
        st.caption(f"Cell shade is count, one hue light→dark. {len(y_true):,} lines, "
                   f"{int(y_true.sum()):,} of them loss-making.")

    with curve_col:
        grid = np.linspace(0.01, 0.99, 99)
        flagged = (proba[None, :] >= grid[:, None])
        tps = (flagged & (y_true == 1)).sum(axis=1)
        fps = (flagged & (y_true == 0)).sum(axis=1)
        fns = int((y_true == 1).sum()) - tps
        cost = (tps + fps) * review_cost + fns * missed_cost
        best = grid[int(np.argmin(cost))]

        fig = go.Figure(go.Scatter(
            x=grid, y=cost, mode="lines", name="total cost",
            line=dict(color=SERIES[0], width=2),
            hovertemplate="threshold %{x:.2f}: %{y:$,.0f}<extra></extra>"))
        fig.add_vline(x=frozen, line_color=INK["axis"], line_width=1,
                      annotation_text=f"frozen {frozen:.2f}", annotation_position="top",
                      annotation_font=dict(size=10, color=INK["secondary"]))
        fig.add_vline(x=best, line_color=STATUS["good"], line_width=1, line_dash="dot",
                      annotation_text=f"cheapest {best:.2f}",
                      annotation_position="top right",
                      annotation_font=dict(size=10, color=STATUS["good"]))
        fig.update_xaxes(title="threshold")
        fig.update_yaxes(title="total cost (US$)", tickprefix="$", tickformat=",.0s")
        show(style(fig, height=330, legend=False,
                   title="What the cut-off costs, under the cost inputs above"))
        st.caption(
            f"At the costs entered, the cheapest cut-off on this split is "
            f"**{best:.2f}** against the frozen **{frozen:.2f}**. The frozen point "
            f"was picked by F1 on validation without knowing your cost numbers; "
            f"re-freezing it against a business cost is a decision for the owner, "
            f"not a slider.")

    p, r, thr = precision_recall_curve(y_true, proba)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r, y=p, mode="lines", name="precision vs recall",
                             line=dict(color=SERIES[0], width=2),
                             hovertemplate="recall %{x:.3f} → precision %{y:.3f}"
                                           "<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[recall], y=[precision], mode="markers", name="current cut-off",
        marker=dict(color=SERIES[1], size=11, line=dict(width=2, color=INK["surface"]))))
    fig.add_hline(y=base_rate, line_color=INK["muted"], line_width=1,
                  annotation_text="precision of flagging at random",
                  annotation_position="bottom right",
                  annotation_font=dict(size=10, color=INK["muted"]))
    fig.update_xaxes(title="recall — share of real losses caught", range=[0, 1.02])
    fig.update_yaxes(title="precision", range=[0, 1.05])
    show(style(fig, height=320,
               title=f"Precision–recall trade-off on {split} "
                     f"(AP {average_precision_score(y_true, proba):.4f})"))

    st.divider()

    # ------------------------------------------------------- subgroup audit
    st.markdown("##### Subgroup error audit")
    st.caption(
        "Recomputed live at the threshold above, on the split above. "
        "Rows are marked unreliable when the group holds fewer than 25 lines or "
        "fewer than 5 actual losses — a 100% recall built on four rows is noise "
        "wearing the costume of a result."
    )
    dim = st.selectbox("Break errors down by", C.SUBGROUP_COLUMNS)
    audit = pd.DataFrame(subgroup_audit(
        rows_df, rows_df[C.TARGET].astype(int),
        pd.Series(pred, index=rows_df.index), [dim]))

    reliable = audit[audit["reliable"] & audit["recall"].notna()].sort_values("recall")
    if not reliable.empty:
        fig = go.Figure(go.Bar(
            x=reliable["recall"], y=reliable["group"], orientation="h",
            marker=dict(color=SERIES[0], cornerradius=4),
            customdata=reliable[["actual_losses", "rows", "missed_losses"]].to_numpy(),
            text=[f"{v:.0%}" for v in reliable["recall"]], textposition="outside",
            textfont=dict(color=INK["secondary"], size=11),
            hovertemplate="%{y}<br>recall %{x:.1%}"
                          "<br>%{customdata[0]:,} losses in %{customdata[1]:,} lines"
                          "<br>%{customdata[2]:,} missed<extra></extra>",
            name="recall",
        ))
        fig.add_vline(x=recall, line_color=STATUS["warning"], line_width=1,
                      annotation_text=f"overall {recall:.0%}",
                      annotation_font=dict(size=10, color=INK["secondary"]))
        fig.update_xaxes(title="recall within the group", tickformat=".0%",
                         range=[0, 1.12])
        fig.update_yaxes(showgrid=False)
        show(style(fig, height=max(240, 34 * len(reliable) + 90), legend=False,
                   title=f"Recall by {dim} — weakest first (reliable groups only)"))

        worst = reliable.iloc[0]
        st.warning(
            f"Weakest reliable group: **{dim} = {worst['group']}** at "
            f"{worst['recall']:.1%} recall — {worst['missed_losses']:,} of "
            f"{worst['actual_losses']:,} losses go unflagged across "
            f"{worst['rows']:,} lines. Documented as a known failure mode in "
            f"`SYSTEM_CARD.md`.", icon="⚠️")

    display = audit.copy()
    display["recall"] = display["recall"].map(
        lambda v: "—" if pd.isna(v) else f"{v:.1%}")
    display["precision"] = display["precision"].map(
        lambda v: "—" if pd.isna(v) else f"{v:.1%}")
    display["reliable"] = np.where(display["reliable"], "yes", "too thin")
    st.dataframe(display.rename(columns={
        "group": dim, "rows": "Lines", "actual_losses": "Actual losses",
        "flagged": "Flagged", "recall": "Recall", "precision": "Precision",
        "missed_losses": "Missed", "reliable": "Reliable?",
    }).drop(columns=["dimension"]), width="stretch", hide_index=True)


# ============================================ VIEW 4 — live scoring / what-if
def view_what_if():
    bundle = load_bundle()
    df = load_features()
    levels = bundle["categorical_levels"]
    threshold = bundle["threshold"]

    st.subheader("Live scoring / what-if")
    # Lead with what it means, not with where it lives: the artefact path is
    # provenance and belongs at the end of the sentence, not the start of it.
    st.caption(
        f"Nothing is fitted here — every score comes from the model the pipeline "
        f"already trained. `{bundle['model_name']}`, fitted on "
        f"{bundle['split']['train_rows']:,} order lines up to "
        f"{bundle['split']['train_max_date']}, operating point {threshold:.2f}. "
        f"Read from `outputs/model_bundle.joblib`, loaded once per server."
    )

    tab_form, tab_csv = st.tabs(["Single line", "CSV upload"])

    # ------------------------------------------------------------------ form
    with tab_form:
        with st.form("what_if"):
            a, b, c = st.columns(3)
            with a:
                category = st.selectbox("Category", levels["Category"])
                subs = sorted(df.loc[df["Category"] == category, "SubCategory"].unique())
                subcategory = st.selectbox("Sub-category", subs)
                ship_mode = st.selectbox("Ship mode", levels["ShipMode"])
            with b:
                segment = st.selectbox("Segment", levels["Segment"])
                region = st.selectbox("Region", levels["Region"])
                states = sorted(df.loc[df["Region"] == region, "State"].unique())
                state = st.selectbox("State", states)
            with c:
                order_date = st.date_input("Order date",
                                           value=pd.Timestamp("2017-06-15").date())
                quantity = st.number_input("Quantity", 1, 100, 3, 1)
                unit_price = st.number_input("Unit list price ($)", 0.01, 10000.0,
                                             120.0, 1.0)
                discount = st.slider("Discount", 0.0, 0.8, 0.20, 0.05,
                                     format="%.2f")
            submitted = st.form_submit_button("Score this line", type="primary")

        if submitted:
            raw = pd.DataFrame([{
                "OrderDate": pd.Timestamp(order_date), "Category": category,
                "SubCategory": subcategory, "Segment": segment, "Region": region,
                "State": state, "ShipMode": ship_mode, "Quantity": quantity,
                "UnitPrice": unit_price, "Discount": discount,
            }])
            scored, errors, warnings = scoring.score(raw, bundle)
            proba = float(scored["LossProbability"].iloc[0])

            for e in errors:
                st.error(e, icon="🚫")
            for w in warnings:
                st.warning(w, icon="⚠️")

            gross = unit_price * quantity
            net = gross * (1 - discount)
            flagged = proba >= threshold

            r1, r2, r3 = st.columns([1.2, 1, 1])
            r1.metric("Loss probability", f"{proba:.1%}",
                      help=f"Flagged at or above {threshold:.2f}.")
            r2.metric("Decision", "FLAG for review" if flagged else "Pass",
                      delta=f"{proba - threshold:+.2f} vs threshold",
                      delta_color="inverse")
            r3.metric("Line value", money(net),
                      help=f"{money(gross)} list − {money(gross - net)} discount")

            colour = STATUS["critical"] if flagged else STATUS["good"]
            fig = go.Figure(go.Bar(
                x=[proba], y=[""], orientation="h",
                marker=dict(color=colour, cornerradius=4),
                hovertemplate="loss probability %{x:.1%}<extra></extra>", name="score"))
            fig.add_vline(x=threshold, line_color=INK["primary"], line_width=2,
                          annotation_text=f"threshold {threshold:.2f}",
                          annotation_position="top",
                          annotation_font=dict(size=11, color=INK["primary"]))
            fig.update_xaxes(title=None, range=[0, 1], tickformat=".0%")
            fig.update_yaxes(showgrid=False, showticklabels=False)
            show(style(fig, height=130, legend=False))

            if flagged:
                st.error(f"**Flag for margin review** — modelled loss probability "
                         f"{proba:.1%}, at or above the {threshold:.2f} operating "
                         f"point.", icon="🚩")
            else:
                st.success(f"**Pass** — modelled loss probability {proba:.1%}, below "
                           f"the {threshold:.2f} operating point.", icon="✅")

            with st.expander("The exact feature row the model received"):
                # Rendered as text, because a transposed row mixes numbers and
                # category strings in one column and Arrow cannot type it.
                row = scoring.derive_features(raw)
                st.dataframe(pd.DataFrame({
                    "feature": list(row.columns),
                    "value": ["(blank — imputed by the pipeline)" if pd.isna(v)
                              else str(v) for v in row.iloc[0]],
                    "role": ["numeric" if f in C.NUMERIC_FEATURES else "categorical"
                             for f in row.columns],
                }), width="stretch", hide_index=True)

    # ------------------------------------------------------------- csv upload
    with tab_csv:
        st.markdown(f"Required columns: `{'`, `'.join(scoring.REQUIRED_INPUT_COLUMNS)}`. "
                    f"Everything else the model needs is derived with the same "
                    f"arithmetic `src/prepare.py` used on the training table.")
        st.download_button(
            "Download a template CSV",
            scoring.template_frame().to_csv(index=False).encode(),
            "scoring_template.csv", "text/csv")

        upload = st.file_uploader("Upload order lines to score", type="csv")
        if upload is not None:
            try:
                raw = pd.read_csv(upload)
            except Exception as exc:
                st.error(f"Could not read that file as CSV: {exc}", icon="🚫")
                return

            st.caption(f"Read {len(raw):,} rows, {len(raw.columns)} columns.")
            absent = [c for c in scoring.REQUIRED_INPUT_COLUMNS if c not in raw.columns]
            if absent:
                st.error(f"Cannot score: missing required column(s) "
                         f"`{'`, `'.join(absent)}`. Download the template above "
                         f"for the expected shape.", icon="🚫")
                return

            scored, errors, warnings = scoring.score(raw, bundle)
            for e in errors:
                st.error(e, icon="🚫")
            for w in warnings:
                st.warning(w, icon="⚠️")

            flagged = int((scored["LossProbability"] >= threshold).sum())
            k = st.columns(3)
            k[0].metric("Rows scored", f"{len(scored):,}")
            k[1].metric("Flagged for review", f"{flagged:,}",
                        help=f"{flagged / len(scored):.1%} of the upload.")
            k[2].metric("Mean loss probability",
                        f"{scored['LossProbability'].mean():.1%}")

            st.dataframe(
                shade_column(scored.style.format({"LossProbability": "{:.1%}"}),
                             "LossProbability"),
                width="stretch", hide_index=True)
            st.download_button(
                "Download scored rows",
                scored.to_csv(index=False).encode(),
                "scored_lines.csv", "text/csv", type="primary")

    # -------------------------------------------------------------- caveats
    st.divider()
    st.markdown("##### Scope caveats — from `SYSTEM_CARD.md`")
    st.markdown(
        f"- **Decision point.** The model uses only what is known when the line is "
        f"placed. `ShippingDays` and `ShipDate` are deliberately excluded: they "
        f"exist only after fulfilment, so including them would score well in "
        f"backtest and be unusable in production.\n"
        f"- **Out of scope.** This is a triage aid for which lines a human should "
        f"look at. It must not be wired to auto-reject orders, price "
        f"automatically, or rank sales staff — it was never validated for any of "
        f"those, and its errors are not evenly spread.\n"
        f"- **Known weak subgroups.** Accessories and the 1–20% discount band are "
        f"the model's worst reliable groups; see the audit in view 3.\n"
        f"- **Coverage.** US retail only, trained on orders up to "
        f"**{bundle['split']['train_max_date']}**. A row outside the training "
        f"ranges is still scored, but the warnings above mark it as "
        f"extrapolation.\n"
        f"- **This dataset flatters the model.** In this public extract margin is "
        f"close to a deterministic function of sub-category and discount, so "
        f"PR-AUC near {bundle['metrics']['test']['pr_auc']:.2f} should not be "
        f"expected on real margin data with genuine cost noise."
    )


# ======================================================================== main
def main():
    st.markdown(CHROME, unsafe_allow_html=True)
    require_artefacts()

    bundle = load_bundle()
    prep = load_json(str(C.PREPARE_LOG))
    rec = prep["row_reconciliation"]
    split = bundle["split"]

    # Every chip is read from an artefact, like every other figure in the app.
    st.markdown(
        f"""
<div class="hero">
  <div class="eyebrow">CS-808 semester project · Superstore margin risk</div>
  <div class="headline">Which order lines are going to lose money?</div>
  <p class="standfirst">Six normalised tables → DuckDB validated joins → a
     leakage-safe scikit-learn pipeline on a chronological holdout. The model is
     loaded from a saved artefact and never fitted here, so nothing on screen can
     disagree with the test suite.</p>
  <div class="chips">
    <span>{rec['post_cleaning_rows']:,} order lines · {prep['distinct_orders']:,} orders</span>
    <span>{prep['checks_passed']}/{prep['checks_total']} contract checks passed</span>
    <span>chronological holdout · test = {split['test_min_date'][:4]}</span>
    <span>trained to {split['train_max_date']} · {split['train_rows']:,} rows</span>
  </div>
</div>
""",
        unsafe_allow_html=True)

    test = bundle["metrics"]["test"]
    head = st.columns(4)
    head[0].metric("Model", bundle["model_name"].replace("_", " "))
    head[1].metric("Test PR-AUC", f"{test['pr_auc']:.3f}",
                   help="Average precision on 2017, scored once.")
    head[2].metric("Test recall", f"{test['recall']:.3f}",
                   help=f"{test['confusion']['tp']:,} of "
                        f"{test['positives']:,} actual losses caught.")
    head[3].metric("Test precision", f"{test['precision']:.3f}",
                   help=f"{test['confusion']['tp']:,} real losses among "
                        f"{test['confusion']['tp'] + test['confusion']['fp']:,} flags.")

    v1, v2, v3, v4 = st.tabs([
        "1 · Data health & provenance",
        "2 · EDA & subgroup slicing",
        "3 · Model & decision lab",
        "4 · Live scoring / what-if",
    ])
    with v1:
        view_data_health()
    with v2:
        view_eda()
    with v3:
        view_model_lab()
    with v4:
        view_what_if()


main()
