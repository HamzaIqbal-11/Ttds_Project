# Data Contract

What the data means, what must be true of it, and where each rule is enforced.
Every claim below is checked in code — by `src/prepare.py` at build time and
independently re-derived by `tests/` — so this document cannot quietly drift
away from the table it describes.

---

## 1. Provenance and licence

| | |
|---|---|
| Origin | `Sample - Superstore.csv` — a public sample retail extract (9,994 US order lines, Jan 2014 – Dec 2017) redistributed widely for teaching and BI tool demos. Committed at `data/source/`. |
| Normalisation | `src/make_raw.py` splits that one wide file into the six tables under `data/raw/`. Committed, so the pipeline runs offline with no download step. |
| Preparation | `src/prepare.py` joins the six tables with DuckDB SQL → `outputs/features.parquet`. |
| Licence | Sample/demo data, not customer data. Names are fictitious. No personal data, no re-identification risk. Used here for coursework. |
| Fingerprint | SHA-256 over all six raw tables: `527d0efd4edfe7e1…`. Recorded in `prepare_log.json`, `experiment_log.json` and the model bundle, so a stale artefact cannot pass as current. |
| Size | 1.3 MB (`data/raw/`) + 2.2 MB (`data/source/`) — well under the 50 MB threshold, so no fetch script is needed. |

---

## 2. Grain

**One row = one product line within one order.**

An order containing four products contributes four rows. This matters for every
denominator in the dashboard: 9,994 rows describe 5,009 distinct orders, so a
per-line rate and a per-order rate are different numbers and are labelled as
such wherever both appear.

Primary key: `SalesLineID` — unique, non-null (checked: `pk_unique[Fact_Sales.SalesLineID]`).

---

## 3. Tables, keys and cardinality

Classic star schema: one fact, five conformed dimensions.

```
                    Dim_Date (1,461)
                           |
     Dim_Customer ---- Fact_Sales ---- Dim_Product
         (793)           (9,994)          (1,894)
                        /        \
              Dim_Geography      Dim_ShipMode
                   (632)              (4)
```

| Table | Rows | Primary key | Joined from the fact by |
|---|---|---|---|
| `Fact_Sales` | 9,994 | `SalesLineID` | — |
| `Dim_Customer` | 793 | `CustomerKey` | `CustomerKey` |
| `Dim_Product` | 1,894 | `ProductKey` | `ProductKey` |
| `Dim_Geography` | 632 | `GeoKey` | `GeoKey` |
| `Dim_ShipMode` | 4 | `ShipModeKey` | `ShipModeKey` |
| `Dim_Date` | 1,461 | `Date` | `OrderDate` |

Every relationship is **many-to-one, single direction**. Enforced in three steps
rather than assumed:

1. **Every primary key is unique and non-null** before it is joined on
   (6 checks).
2. **Every foreign key resolves** — orphan rows counted by anti-join, must be
   zero (5 checks).
3. **The join does not change the row count** — 9,994 in, 9,994 out
   (`join_no_fanout`). A `LEFT JOIN` onto a non-unique dimension cannot drop
   rows but will happily duplicate them, and that is the most common way a
   working-looking dashboard starts reporting inflated totals.

### Why surrogate keys exist

`CustomerKey`, `ProductKey`, `GeoKey`, `ShipModeKey` are integers minted in
`src/make_raw.py`; they are **not** in the source file. The source's natural
keys are not clean: **the same `Product ID` appears against different
`Product Name` values**, so joining on it would turn a many-to-one relationship
into many-to-many and fan rows out. The product key therefore interns the full
`(id, category, sub-category, name)` tuple.

### Why `ShipDate` is not joined to the calendar

Deliberately left unconnected. With two date relationships live, "March sales"
becomes ambiguous — ordered in March, or shipped in March? One grain, one
calendar join.

### Why `Dim_Date` has 1,461 rows

Every day of 2014–2017, including the **224 days with no orders**. A gapless
calendar means a monthly aggregate cannot silently skip a quiet month. Those 224
unreferenced rows are reported by the foreign-key check and are expected, not a
fault.

---

## 4. Column dictionary

`availability` is the column that decides what may be modelled: **known at order
time** values are usable at the real decision point; anything else is future
information. See §6.

### Facts (measures)

| Column | Type | Valid range | Null? | Availability | Notes |
|---|---|---|---|---|---|
| `Sales` | float | > 0 | never | at order time | Line revenue after discount. Observed 0.44 – 22,638. |
| `Quantity` | int | 1 – 100 | never | at order time | Observed 1 – 14. |
| `Discount` | float | 0.0 – 1.0 | never | at order time | Observed 0.0 – 0.8. Spiky, not continuous: 4,798 lines at exactly 0.0, 3,657 at exactly 0.2. |
| `GrossSales` | float | > 0 | never | at order time | **Derived:** `Sales / (1 - Discount)`. List price before discount. |
| `DiscountAmount` | float | ≥ 0 | never | at order time | **Derived:** `GrossSales - Sales`. |
| `UnitPrice` | float | > 0 | never | at order time | **Derived:** `GrossSales / Quantity`. `NULL` if `Quantity` is absent — never 0. |
| `Profit` | float | unbounded | never | **after settlement** | Can be negative. **Target source — banned as a feature.** |
| `ProfitMargin` | float | unbounded | if `Sales` ≤ 0 | **after settlement** | **Derived:** `Profit / Sales`. Banned as a feature. |
| `ShippingDays` | int | 0 – 365 | never | **after fulfilment** | **Derived:** `ShipDate - OrderDate`. Observed 0 – 7. Banned as a feature. |

### Dimension attributes

| Column | Type | Cardinality | Null? | Availability |
|---|---|---|---|---|
| `Category` | text | 3 | never | at order time |
| `SubCategory` | text | 17 | never | at order time |
| `ProductName` | text | 1,894 | never | at order time |
| `Segment` | text | 3 (Consumer, Corporate, Home Office) | never | at order time |
| `Region` | text | 4 (Central, East, South, West) | never | at order time |
| `State` | text | 49 | never | at order time |
| `City` | text | 531 | never | at order time |
| `ShipMode` | text | 4 | never | at order time |
| `CustomerName` | text | 793 | never | at order time |
| `OrderDate` | date | 2014-01-03 – 2017-12-30 | never | at order time |
| `ShipDate` | date | — | never | **after fulfilment** |

### Engineered features and target

| Column | Type | Definition |
|---|---|---|
| `DiscountBand` | text, **ordered** | `0%` / `1-20%` / `21-40%` / `>40%`. Upper bound inclusive — a line at exactly 0.20 is `1-20%`. |
| `OrderMonthName` | text | 12 levels, from `Dim_Date`. |
| `OrderQuarter` | text | `Q1`–`Q4`. |
| `IsWeekendOrder` | text | `Yes` / `No`. |
| `OrderYear` | int | 2014–2017. Used for the split and for EDA; **banned as a feature** (§6). |
| `Split` | text | `train` / `val` / `test`, assigned by order date (§5). |
| **`IsLoss`** | int 0/1 | **The target.** `1` when `Profit < 0`. Positive rate **18.72%** (1,871 of 9,994). |

---

## 5. Split definition

Cut by calendar date in `prepare.py`, so training, the test suite and the
dashboard all see identical rows.

| Split | Window | Rows | Loss rate |
|---|---|---|---|
| train | 2014-01-03 → 2015-12-31 | 4,095 | 18.90% |
| val | 2016-01-02 → 2016-12-31 | 2,587 | 18.44% |
| test | 2017-01-01 → 2017-12-30 | 3,312 | 18.72% |

Required properties, all tested:

- `max(train) < min(val)` and `max(val) < min(test)` — strict, no overlap.
- The three splits are **disjoint and exhaustive** over `SalesLineID`.
- **No order straddles two splits.** An order's lines share one order date, so
  they land together; if they did not, sibling lines of the same order would sit
  on both sides of the holdout and leak.

The near-identical loss rate across all three windows is a useful property, not
a coincidence to brush past: it means the chronological cut does not also
introduce a class-balance shift, so a change in score between splits is about
the model, not about the target drifting.

---

## 6. Missing-value policy

**Nothing is imputed at the data layer. Missing stays missing.**

- `prepare.py` writes `NULL`, never `0`, for anything undetermined — e.g.
  `UnitPrice` is `NULL` (not `0`) when `Quantity` is absent.
- Columns where a literal `0` would be a stand-in for "unknown" rather than a
  real measurement — `Sales`, `GrossSales`, `UnitPrice`, `Quantity` — are
  checked to contain **no zeros at all** (`no_sentinel_zero[*]`).
- Imputation happens **only inside the fitted scikit-learn pipeline**, so it is
  learnt on training rows alone. Filling values before the split is the quiet
  form of leakage: validation statistics end up baked into training features.

**The current extract has zero missing values** across all 40 columns and 9,994
rows — and the policy still matters, because the *scoring* path will see blanks
even though the training table has none. The what-if form and uploaded CSVs can
omit fields; those rows are imputed by the pipeline (numeric → training median,
categorical → an explicit `MISSING` level) and the dashboard states that it
happened. `tests/test_scoring.py` verifies a blank quantity does not become a
number and a blank discount does not inherit a discount band.

---

## 7. Feature eligibility — what the model may not see

Five columns are kept in `features.parquet` for auditing and dashboard charts
but are **withheld from the model**, each for a stated reason
(`src/config.py: EXCLUDED_LEAKY`):

| Withheld | Why |
|---|---|
| `Profit` | The target is `Profit < 0`. Direct label leakage. |
| `ProfitMargin` | A monotone function of `Profit`. The same leakage, one step removed. |
| `ShipDate` | Does not exist when the order is placed. |
| `ShippingDays` | Derived from `ShipDate` — future information at the decision point. It is predictive, and using it would score well in backtest and be unusable in production. |
| `OrderYear` | The split variable. Test years never appear in training, so the model would be asked to extrapolate on a feature it cannot have learnt. |

Enforced three ways: `train.py` refuses to run if the lists overlap; a test
asserts the same from config; and a further test reads the column list out of
the **fitted** `ColumnTransformer` inside the saved bundle, so a model trained
before the config was tightened would still be caught.

---

## 8. Where each rule is enforced

| Rule | Build-time check (`prepare.py`) | Independent test |
|---|---|---|
| Primary keys unique & non-null | `pk_unique[*]` ×6 | `test_primary_key_unique_and_complete` |
| Foreign keys resolve | `fk_resolves[*]` ×5 | `test_every_prepare_contract_check_passed` |
| Join does not fan out | `join_no_fanout`, `join_resolved[*]` | `test_row_reconciliation_loses_nothing` |
| Numeric bounds | `bounds[*]` ×7 | `test_numeric_bounds_hold` |
| No sentinel zeros | `no_sentinel_zero[*]` ×4 | `test_no_unflagged_sentinel_zeros` |
| Derived identities hold | — | `test_derived_columns_are_internally_consistent` |
| Target matches its definition | `target_binary`, `target_not_degenerate` | `test_target_is_binary_and_matches_its_definition` |
| Missingness as declared | reported in the log | `test_missingness_matches_the_declared_policy` |
| Split chronological & disjoint | `split_chronological` | `test_splits_are_chronological_and_non_overlapping`, `test_no_order_straddles_two_splits` |
| Leaky columns withheld | `train.py` pre-flight | `test_leaky_columns_are_not_features`, `test_fitted_pipeline_never_received_a_leaky_column` |
| SQL and Python derivations agree | — | `test_derivation_reproduces_the_training_table` |

`prepare.py` runs **33 contract checks** and exits non-zero if any fails — it
will not write a feature table it cannot certify. The dashboard's view 1 shows
the live pass/fail state and the full check list.

---

## 9. Known quirks of this extract

- **`Product ID` is not unique** against product name. Handled with surrogate
  keys (§3). This is the single most important quirk in the source.
- **`Discount` is spiky, not continuous.** 85% of lines sit at exactly 0.0 or
  0.2. `DiscountBand` exists so the linear model has a shape it can use and the
  what-if form has a readable control.
- **224 calendar days carry no orders.** Expected; see §3.
- **No sales targets in the source.** So no "target vs actual" view exists
  anywhere in the dashboard. Inventing a target line to make a chart look
  complete would be fabrication.
- **The target is nearly deterministic here.** In this extract margin is close
  to a fixed function of sub-category and discount, which is why a one-variable
  discount rule already reaches 0.75 PR-AUC. Real margin data carries cost
  noise that this file does not. See `SYSTEM_CARD.md` § Limitations.
