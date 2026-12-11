# Superstore Margin Risk — CS-808 Semester Project

An end-to-end, locally reproducible pipeline that answers one operational
question: **which order lines are going to lose money, and what does it cost to
review them?**

Six normalised tables → DuckDB validated joins → a leakage-safe scikit-learn
pipeline on a chronological holdout → 41 automated checks → a four-view
Streamlit dashboard.

| | |
|---|---|
| Grain | one product line within one order (9,994 lines, 5,009 orders, 2014–2017) |
| Target | `IsLoss` = `Profit < 0` — 18.72% of lines |
| Split | chronological: train 2014–15 · val 2016 · test 2017 |
| Selected model | `HistGradientBoostingClassifier`, **test PR-AUC 0.956** |
| Honest comparator | a single fitted discount cut-off — 0.752 PR-AUC; the model beats it by **+0.204** |
| Verification | 41 pytest checks, 33 build-time data-contract checks |

---

## Quickstart

Three commands from the repository root. Every path in the code is derived from
the source file's own location, so the repository runs from any directory
without edits, and all input data is committed — nothing is downloaded.

```bash
python -m pip install -r requirements.txt

python src/prepare.py && python src/train.py && python -m pytest

python -m streamlit run app.py
```

Then open <http://localhost:8501>.

**Requires Python 3.11+** (built and tested on 3.14.0, Windows 11). Expected
runtime on a laptop: prepare ~3 s, train ~20 s, tests ~7 s.

> **Use `python -m streamlit`, not bare `streamlit`.** On a fresh `pip install
> --user`, the `streamlit.exe` shim lands in a Scripts directory that is often
> not on `PATH`. `python -m streamlit` works regardless and is the form we
> tested.

<details>
<summary>If something goes wrong</summary>

| Symptom | Cause and fix |
|---|---|
| `streamlit: command not found` | The Scripts dir is not on `PATH`. Use `python -m streamlit run app.py`. |
| Dashboard shows "Artefacts not built yet" | `prepare.py`/`train.py` have not run. Run them; the app reads artefacts and never trains. |
| `prepare.py` exits non-zero | A data-contract check failed — it refuses to write a feature table it cannot certify. The failing check and its detail are printed; the full list is in `outputs/prepare_log.json`. |
| Tests fail with "Build the artefacts first" | Same: run the two scripts before `pytest`. |
| `pyarrow`/`duckdb` wheel fails to build | You are on Python ≤ 3.10 or an unusual platform. All pins publish wheels for 3.11–3.14. |

No step requires editing a path, a config file, or an environment variable.
</details>

---

## Repository layout

```
cs808-project/
├── README.md                    this file
├── SYSTEM_CARD.md               1-page model card: scope, failure modes, drift triggers
├── DATA_CONTRACT.md             grain, keys, dtypes, ranges, missingness, leakage policy
├── requirements.txt             exact pins
├── .streamlit/config.toml       light theme — the chart palette is validated for it
├── data/
│   ├── source/
│   │   └── Sample - Superstore.csv     original public extract (provenance)
│   └── raw/                            the six normalised tables the pipeline consumes
│       ├── Fact_Sales.csv              9,994 rows, PK SalesLineID
│       ├── Dim_Customer.csv            793    │ Dim_Product.csv      1,894
│       ├── Dim_Geography.csv           632    │ Dim_ShipMode.csv         4
│       └── Dim_Date.csv              1,461
├── src/
│   ├── config.py                paths, seed, split dates, feature lists, contract bounds
│   ├── make_raw.py              provenance: wide extract → six tables (optional)
│   ├── prepare.py               DuckDB validated joins → features.parquet
│   ├── baselines.py             the discount-rule incumbent
│   ├── train.py                 chronological split, 4 models → bundle + experiment log
│   └── scoring.py               user input → model-ready rows, with validation
├── tests/
│   ├── conftest.py              fixtures over the built artefacts
│   ├── test_pipeline.py         26 checks: schema, contract, split, leakage, smoke
│   └── test_scoring.py          15 checks: the dashboard's input path
├── outputs/                     generated, and committed (see § Deployment)
│   ├── features.parquet         9,994 × 40
│   ├── prepare_log.json         row reconciliation + all 33 contract checks
│   ├── model_bundle.joblib      fitted pipeline + threshold + metadata
│   └── experiment_log.json      every run: params, splits, metrics, input hash
└── app.py                       four-view Streamlit dashboard
```

---

## The pipeline

### 1 · `src/prepare.py` — validated joins

DuckDB SQL (CTEs over the star schema) wrapped in **33 contract checks**. The
transformation is unremarkable; the checks are the point:

- **Every primary key unique and non-null** before it is joined on (6 checks).
- **Every foreign key resolves** — orphans counted by anti-join (5 checks).
- **The join does not change the row count** — 9,994 in, 9,994 out. A `LEFT
  JOIN` onto a non-unique dimension cannot drop rows but will happily duplicate
  them, which is the most common way a working-looking dashboard starts
  reporting inflated totals.
- **Declared bounds hold**, and the four columns where a `0` would really mean
  "unknown" contain no zeros.
- **Nothing is imputed.** Missing stays missing, so the modelling step can
  decide on training data alone.

It **exits non-zero if any check fails** and writes no feature table — a
pipeline that cannot certify its output should not produce one.

> Why surrogate keys exist: the source's `Product ID` is **not unique** — the
> same id appears against different product names — so joining on it would turn
> a many-to-one relationship into many-to-many. `src/make_raw.py` interns the
> full descriptive tuple instead. This is the most important quirk in the source
> data; see `DATA_CONTRACT.md` §3.

### 2 · `src/train.py` — leakage-safe modelling

**Chronological split**, cut by order date in `prepare.py` so training, tests
and dashboard all see identical rows. Not a random split: the grain is
time-ordered, and a random cut would let the model see December while predicting
January of the same year.

**All preprocessing lives inside the `Pipeline`** — median imputation, scaling,
one-hot encoding with `handle_unknown="ignore"` — so it is fitted on training
rows only. Fitting an imputer on the full frame before splitting is the quiet
version of leakage.

**Five columns are withheld from the model**, each with a recorded reason:

| Withheld | Why |
|---|---|
| `Profit` | the target is `Profit < 0` — direct label leakage |
| `ProfitMargin` | a monotone function of `Profit` |
| `ShipDate` | does not exist when the order is placed |
| `ShippingDays` | derived from `ShipDate` — **predictive, and unusable in production**: it would score well in backtest and not exist at the real decision point |
| `OrderYear` | the split variable; test years never appear in training |

**Four models under identical preprocessing and splits.** The threshold is tuned
on validation only; the frozen winner is then scored **once** on test.

| Model | Kind | Val PR-AUC | Test PR-AUC | Precision | Recall | Accuracy |
|---|---|---|---|---|---|---|
| `prior_rate_baseline` | naive | 0.1844 | 0.1872 | 0.000 | 0.000 | **0.813** |
| `discount_rule_baseline` | one fitted discount cut-off | 0.7529 | 0.7520 | 0.976 | 0.716 | 0.944 |
| `logistic_regression` | linear | 0.9397 | 0.9459 | 0.893 | 0.784 | 0.942 |
| **`hist_gradient_boosting`** | **selected** | **0.9511** | **0.9563** | 0.875 | 0.858 | 0.951 |

**Read PR-AUC, not accuracy.** With 18.7% positives, flagging nothing scores
81.3% accuracy and catches zero losses — which is precisely what the naive
baseline does. The real comparator is the **discount rule**: one fitted
threshold on one column, the policy a margin analyst would write by hand. It is
deliberately included so the project cannot claim credit for beating a straw
man. The selected model beats it by **+0.204 PR-AUC**, catching 532 of 620 real
losses against the rule's 444, at 76 false flags against 11.

### 3 · `tests/` — 41 automated checks

```bash
python -m pytest -v
```

Rules are **re-derived from the data** rather than read back out of
`prepare.py`'s log, so a bug in `prepare.py` cannot certify itself.

| Group | Representative checks |
|---|---|
| Schema & contract | required columns and dtypes; PK unique; row reconciliation raw → join → clean; declared bounds; no sentinel zeros; derived identities (`Sales == GrossSales × (1 − Discount)`); target matches `Profit < 0`; declared missingness |
| Split & leakage | `max(train) < min(val) < min(test)`; splits disjoint **and** exhaustive; **no order straddles two splits**; leaky columns absent from config **and** from the fitted `ColumnTransformer` inside the saved bundle; one threshold used on both val and test; all artefacts carry the same input hash |
| Smoke | bundle loads and scores; **every numeric blank plus three unseen categories at once** still returns a finite probability; single-row and batch scoring agree to 1e-9; the winner beats **every** baseline on test; the naive baseline scores ≈ the base rate (a sanity anchor on the metric itself); subgroup audit carries its denominators |
| Scoring path | the Python derivation in `scoring.py` reproduces the **SQL** derivation on 400 real rows; discount-band edges match the SQL `CASE`; blanks stay blank; unseen categories warn but still score; the downloadable CSV template satisfies its own contract |

---

## The dashboard

`python -m streamlit run app.py` — four views. The model is loaded from
`outputs/model_bundle.joblib` and **never fitted in the app**; every figure is
read from the artefacts the pipeline wrote, so the dashboard cannot disagree
with the test suite.

**1 · Data health & provenance.** The full provenance chain, grain, row
reconciliation (raw → join → clean → dropped), live contract pass/fail with all
33 checks, raw table inventory, missingness by column *and* by year, input hash.

**2 · EDA & subgroup slicing.** One filter row scoping everything below it; KPIs
that carry their denominators; monthly sales and profit on **one** shared axis;
sales by sub-category; loss rate by discount band, each bar direct-labelled with
its own numerator and denominator; sales-vs-profit scatter on a log axis.

**3 · Model & decision lab.** All four models side by side on validation *and*
test; an interactive threshold slider driving a live confusion matrix and
precision/recall; **editable cost inputs** with a total-cost curve that marks
both the frozen operating point and the cost-optimal one; the precision–recall
curve; and a live subgroup error audit that marks groups too thin to trust.

**4 · Live scoring / what-if.** A form and a CSV uploader, both routed through
`src/scoring.py` so a typed value and an uploaded value are validated and
derived identically. Out-of-contract values and categories absent from training
are reported per row; the row is still scored, labelled as extrapolation. Shows
the exact feature row the model received, and the scope caveats from the system
card.

### Chart conventions

Charts follow a few rules deliberately, and the captions say why on screen:

- **Never two y-axes.** Sales and profit are the same unit, so they share one
  axis; the smaller line genuinely is smaller.
- **One measure, one colour.** Bars are not shaded by their own length — that
  would re-encode information the bars already carry.
- **Ordered categories get an ordered ramp.** Discount bands use a four-step
  single-hue ramp; nominal categories do not.
- **Polarity gets a diverging pair.** Profit/loss is blue↔red, not two arbitrary
  palette slots.
- **Denominators on screen.** A rate over 59 lines must not read like a rate
  over 4,798, so both numerator and denominator are labelled.
- **Every chart has a table view**, so no value is reachable only by hover.
- The categorical palette is a validated colour-blind-safe set checked against
  the light chart surface the app pins via `.streamlit/config.toml`.

---

## Deployment

**Local is the supported path** and the one the course requires — the three
quickstart commands, on a clean environment, with no edits. A hosted copy is
optional and does not replace it.

### Hosted copy (optional)

The app is deployable on **Streamlit Community Cloud** as-is: point it at this
repository and `app.py`, and it reads `requirements.txt` itself. Nothing in the
code needs changing — all paths are derived from each source file's own
location, and all input data is committed.

Two things make that work, and they are the reason for choices that would
otherwise look odd:

1. **`outputs/` is committed.** A hosting platform runs `app.py` only; there is
   no step that would execute `prepare.py` and `train.py` first. Without the
   artefacts in the repository the hosted app would correctly report that they
   are missing and refuse to show anything. Staleness is prevented by the
   input-hash test rather than by leaving the files out — see `.gitignore`.
2. **Dependencies are pinned exactly.** `model_bundle.joblib` is a pickle of a
   fitted scikit-learn pipeline, so the serving environment must hold the same
   scikit-learn it was fitted with (1.9.1). An unpinned install is the usual
   cause of a bundle that loads locally and fails in the cloud.

If the hosted build fails to resolve dependencies, the cause is almost always
the Python version: these pins are current releases and need **3.11+**. Select
3.12 or 3.13 in the platform's advanced settings.

### Platforms that will not work

**Vercel, Netlify, GitHub Pages, and AWS Lambda cannot host this app** — not as
a configuration problem, but structurally. They serve static files or
short-lived serverless functions. Streamlit is a long-running stateful server
that holds an open WebSocket per viewer and keeps the fitted model resident in
memory between interactions. There is nothing to configure: the execution model
is different. Anywhere that runs a persistent Python process works — Streamlit
Community Cloud, Hugging Face Spaces, Render, Railway, or a container.

---

## Findings worth defending

1. **The target is nearly deterministic in this extract.** A single discount
   threshold reaches 0.752 PR-AUC, because margin here is close to a fixed
   function of sub-category and discount. Test PR-AUC 0.956 is a statement about
   *this file*, not a production forecast. `SYSTEM_CARD.md` says so explicitly.
2. **The model's failure mode is coherent and is the real result.** It misses
   losses *not* explained by deep discounting: 0.286 recall on `Accessories`,
   0.511 in the `1–20%` discount band (1,267 test lines — the largest failure
   surface). At shallow discounts a loss comes from **unit cost, which is absent
   from the data entirely**. The ceiling is the data's, not the model's — adding
   cost data beats any amount of tuning.
3. **`ShippingDays` is the trap in this dataset.** It is genuinely predictive
   and would raise the score, and it does not exist when the order is placed.
   Excluding it costs measurable accuracy and is the correct call.
4. **Accuracy is the wrong headline here** and the dashboard refuses to lead
   with it: the do-nothing baseline scores 81.3%.

---

## Team member contributions

<!-- ===================================================================== -->
<!--  FILL THIS IN BEFORE SUBMITTING — the only placeholder in the repo.   -->
<!--  Replace every [square bracket] below with a real name and roll no.   -->
<!--  A 2-person team: delete one row and move its files to the others.    -->
<!--  Course policy ties individual grades to this table, and the viva      -->
<!--  asks each member to defend the files credited to them — so credit     -->
<!--  what each person can actually explain, not an even-looking split.     -->
<!-- ===================================================================== -->

| Member | Roll no. | Owned | Specifically |
|---|---|---|---|
| **[Name 1]** | **[Roll no.]** | Data contract & preparation | `src/make_raw.py`, `src/prepare.py`, `DATA_CONTRACT.md`, the 33 contract checks |
| **[Name 2]** | **[Roll no.]** | Modelling & verification | `src/train.py`, `src/baselines.py`, `tests/` (41 checks), `SYSTEM_CARD.md` |
| **[Name 3]** | **[Roll no.]** | Dashboard & scoring path | `app.py` (4 views), `src/scoring.py`, chart conventions, `README.md` |

---

## AI assistance disclosure

Per course policy, AI assistance is disclosed in full.

**Tool.** Claude (Anthropic), via Claude Code.

**What it was used for.** Substantially all of the initial implementation:
`src/` (config, make_raw, prepare, baselines, train, scoring), `tests/`,
`app.py`, and the three Markdown documents. `src/make_raw.py` is adapted from a
star-schema script the team had written earlier for a Power BI version of this
dataset; the Power BI report's page structure informed view 2's chart selection.

**Design decisions the team directed.** Choice of dataset; the decision to
rebuild as a Streamlit product rather than reuse the Power BI report; the
margin-risk framing and `Profit < 0` target; the chronological split boundaries;
and the inclusion of a discount-rule baseline rather than only a naive one.

**Verification performed.** Every reported figure in this README,
`SYSTEM_CARD.md` and `DATA_CONTRACT.md` is read from `outputs/prepare_log.json`
or `outputs/experiment_log.json` as generated by the committed code — none is
transcribed by hand. The full suite is reproducible with the three quickstart
commands. No metric in this repository is hardcoded and no test is stubbed.

**Team responsibility.** Each member is responsible for being able to explain,
line by line, the code credited to them in the table above, including the SQL in
`prepare.py`, the leakage defences in `train.py`, each assertion in `tests/`,
and the dashboard logic in `app.py`. Code that a member cannot explain in the
viva should be reviewed and rewritten by that member before submission.

---

## Course requirement mapping

| Requirement | Where |
|---|---|
| §2.1 Multi-table relational data + validated joins | `data/raw/` (6 tables), `src/prepare.py`, `DATA_CONTRACT.md` §3 |
| §2.1 Explicit data contract | `DATA_CONTRACT.md` |
| §2.2 Reproducible deterministic preparation | `src/prepare.py` → `outputs/features.parquet`, row reconciliation in `prepare_log.json` |
| §2.3 Leakage-safe pipeline, valid split, honest baseline | `src/train.py`, `src/baselines.py`, `SYSTEM_CARD.md` § Validation |
| §2.3 Serialized artefact + experiment log | `outputs/model_bundle.joblib`, `outputs/experiment_log.json` |
| §2.4 Automated verification (≥5 tests) | `tests/` — **41** |
| §2.5 Four-view interactive dashboard | `app.py` |
| §2.6 README + 1-page system card | this file, `SYSTEM_CARD.md` |

**Note on the related Power BI work.** A Power BI report over the same public
extract exists in the team's other coursework. This repository is a separate
deliverable with its own repo, as required: the Power BI report has no model, no
tests, and no scoring path, while the engineered artefacts here — the contract
checks, the leakage-safe pipeline, the test suite, and views 3 and 4 — are new.
Only the normalisation step (`src/make_raw.py`) and the chart selection in view 2
derive from it.
