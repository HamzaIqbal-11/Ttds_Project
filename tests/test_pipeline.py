"""Verification suite for the margin-risk pipeline.

Three groups, each answering a question that a passing script alone cannot:

  schema / contract  does the feature table still mean what DATA_CONTRACT.md says?
  split / leakage    could the reported scores have been inflated by information
                     the model should not have had?
  smoke              does the serialised artefact actually load and score, including
                     the ugly inputs the dashboard will hand it?

The checks are re-derived from the data here rather than read back out of
prepare.py's log, so a bug in prepare.py cannot certify itself. Where a log value
is asserted, it is cross-checked against the parquet.
"""

import numpy as np
import pandas as pd
import pytest
from pandas.api import types as ptypes


# ============================================================ schema / contract
def test_raw_tables_present(cfg):
    """The repository must carry its own input; nothing is fetched at run time."""
    for name, spec in cfg.RAW_TABLES.items():
        path = cfg.DATA_RAW / spec["file"]
        assert path.exists(), f"missing raw table {name} at {path}"
        assert path.stat().st_size > 0, f"{name} is empty"


def test_required_columns_present(features, cfg):
    missing = sorted(set(cfg.REQUIRED_PARQUET_COLUMNS) - set(features.columns))
    assert not missing, f"feature table is missing required columns: {missing}"


def test_declared_dtypes(features, cfg):
    """Declared numerics must be numeric, declared categoricals must be text, and
    OrderDate must be a real timestamp — not strings that happen to sort."""
    for col in cfg.NUMERIC_FEATURES:
        assert ptypes.is_numeric_dtype(features[col]), f"{col} is {features[col].dtype}"
    for col in cfg.CATEGORICAL_FEATURES:
        assert not ptypes.is_numeric_dtype(features[col]), (
            f"{col} is numeric ({features[col].dtype}); one-hot encoding it would "
            f"treat its codes as a magnitude"
        )
    assert ptypes.is_datetime64_any_dtype(features["OrderDate"])


def test_primary_key_unique_and_complete(features, prepare_log):
    pk = features["SalesLineID"]
    assert pk.is_unique, f"{int(pk.duplicated().sum())} duplicate SalesLineID values"
    assert pk.notna().all(), "SalesLineID contains nulls"
    assert len(features) == prepare_log["row_reconciliation"]["raw_fact_rows"]


def test_row_reconciliation_loses_nothing(features, prepare_log):
    """raw -> post-join -> post-cleaning must reconcile exactly.

    A join that fans out or a filter that quietly drops rows is the usual cause
    of a dashboard whose totals do not match the source system.
    """
    rec = prepare_log["row_reconciliation"]
    assert rec["raw_fact_rows"] == rec["post_join_rows"], "join changed the row count"
    assert rec["post_join_rows"] == rec["post_cleaning_rows"], "cleaning dropped rows"
    assert rec["rows_dropped"] == 0
    assert len(features) == rec["post_cleaning_rows"]


def test_numeric_bounds_hold(features, cfg):
    for col, (low, high) in cfg.NUMERIC_BOUNDS.items():
        present = features[col].dropna()
        if low is not None:
            assert (present >= low).all(), (
                f"{col} has {int((present < low).sum())} values below {low} "
                f"(min {present.min()})"
            )
        if high is not None:
            assert (present <= high).all(), (
                f"{col} has {int((present > high).sum())} values above {high} "
                f"(max {present.max()})"
            )


def test_no_unflagged_sentinel_zeros(features, cfg):
    """In these columns a 0 would stand in for "unknown" rather than record a
    measurement, so the contract forbids one existing unexplained."""
    for col in cfg.SENTINEL_ZERO_FORBIDDEN:
        zeros = int((features[col] == 0).sum())
        assert zeros == 0, f"{col} contains {zeros} zero values; see DATA_CONTRACT.md"


def test_derived_columns_are_internally_consistent(features):
    """GrossSales, DiscountAmount and UnitPrice are computed, so they must still
    satisfy the identities they were defined by."""
    f = features
    assert np.allclose(f["Sales"], f["GrossSales"] * (1 - f["Discount"]), rtol=1e-6), \
        "Sales != GrossSales * (1 - Discount)"
    assert np.allclose(f["DiscountAmount"], f["GrossSales"] - f["Sales"], atol=1e-4), \
        "DiscountAmount != GrossSales - Sales"
    assert np.allclose(f["UnitPrice"], f["GrossSales"] / f["Quantity"], rtol=1e-6), \
        "UnitPrice != GrossSales / Quantity"


def test_target_is_binary_and_matches_its_definition(features, cfg):
    target = features[cfg.TARGET]
    assert set(target.unique()) <= {0, 1}, f"target values {sorted(target.unique())}"
    expected = (features["Profit"] < 0).astype(int)
    assert (target == expected).all(), "IsLoss disagrees with Profit < 0"
    rate = target.mean()
    assert 0.01 < rate < 0.99, f"degenerate target: positive rate {rate:.4f}"


def test_missingness_matches_the_declared_policy(features, prepare_log):
    """Missing values are preserved, never zero-filled, so the parquet's actual
    missingness must equal what the contract log reports."""
    actual = {c: int(features[c].isna().sum()) for c in features.columns
              if int(features[c].isna().sum()) > 0}
    assert actual == prepare_log["missing_values_by_column"], (
        f"undeclared missingness: {set(actual) ^ set(prepare_log['missing_values_by_column'])}"
    )


def test_every_prepare_contract_check_passed(prepare_log):
    failed = [c["check"] for c in prepare_log["checks"] if not c["passed"]]
    assert not failed, f"contract checks failed: {failed}"
    assert prepare_log["checks_total"] >= 20, "contract check coverage shrank unexpectedly"


# ============================================================= split / leakage
def test_splits_are_chronological_and_non_overlapping(splits):
    """The defining property of the holdout: every validation row is strictly
    after every training row, and every test row strictly after every
    validation row. A random split would break this immediately.
    """
    train, val, test = splits["train"], splits["val"], splits["test"]
    assert len(train) and len(val) and len(test), "an empty split"
    assert train["OrderDate"].max() < val["OrderDate"].min(), (
        f"train reaches {train['OrderDate'].max()} but val starts "
        f"{val['OrderDate'].min()}"
    )
    assert val["OrderDate"].max() < test["OrderDate"].min(), (
        f"val reaches {val['OrderDate'].max()} but test starts "
        f"{test['OrderDate'].min()}"
    )


def test_splits_partition_the_table_exactly(features, splits):
    """Disjoint and exhaustive: no row is scored twice, none goes unscored."""
    ids = {p: set(s["SalesLineID"]) for p, s in splits.items()}
    assert not (ids["train"] & ids["val"]), "rows shared between train and val"
    assert not (ids["train"] & ids["test"]), "rows shared between train and test"
    assert not (ids["val"] & ids["test"]), "rows shared between val and test"
    assert set().union(*ids.values()) == set(features["SalesLineID"])


def test_no_order_straddles_two_splits(features):
    """An order's lines share one order date, so they must land in one split.
    If they did not, lines of the same order would sit on both sides of the
    holdout and the sibling lines would leak.
    """
    per_order = features.groupby("OrderID")["Split"].nunique()
    straddling = per_order[per_order > 1]
    assert straddling.empty, f"{len(straddling)} orders span splits: {list(straddling.index[:5])}"


def test_leaky_columns_are_not_features(cfg):
    overlap = sorted(set(cfg.FEATURES) & set(cfg.EXCLUDED_LEAKY))
    assert not overlap, f"leaky columns declared as features: {overlap}"


def test_fitted_pipeline_never_received_a_leaky_column(bundle, cfg):
    """Checked against the artefact, not the config: this reads the column list
    the fitted ColumnTransformer actually holds, so a model trained before the
    config was tightened would still be caught.
    """
    declared = set(bundle["features"])
    for col, reason in cfg.EXCLUDED_LEAKY.items():
        assert col not in declared, f"{col} reached the model — {reason}"

    prep = bundle["pipeline"].named_steps.get("prep")
    if prep is not None:   # the rule baseline has no ColumnTransformer
        seen = {c for _, _, cols in prep.transformers_ for c in (cols if isinstance(cols, list) else [])}
        for col in cfg.EXCLUDED_LEAKY:
            assert col not in seen, f"{col} is wired into the fitted preprocessor"


def test_bundle_split_boundaries_agree_with_the_data(bundle, splits):
    s = bundle["split"]
    assert s["strategy"].startswith("chronological")
    assert s["train_max_date"] == str(splits["train"]["OrderDate"].max().date())
    assert s["val_min_date"] == str(splits["val"]["OrderDate"].min().date())
    assert s["test_min_date"] == str(splits["test"]["OrderDate"].min().date())
    assert s["train_max_date"] < s["val_min_date"] < s["test_min_date"]


def test_artefacts_were_built_from_the_same_raw_bytes(bundle, prepare_log, experiment_log):
    """Ties model, log and feature table to one input hash, so a stale artefact
    reported alongside fresh data cannot pass unnoticed."""
    assert bundle["raw_data_sha256"] == prepare_log["raw_data_sha256"]
    assert experiment_log["raw_data_sha256"] == prepare_log["raw_data_sha256"]


# ======================================================================= smoke
def test_bundle_loads_and_scores_a_valid_sample(bundle, features, cfg):
    sample = features[cfg.FEATURES].head(32)
    proba = bundle["pipeline"].predict_proba(sample)

    assert proba.shape == (32, 2), f"unexpected output shape {proba.shape}"
    assert np.isfinite(proba).all(), "non-finite probabilities"
    assert ((proba >= 0) & (proba <= 1)).all(), "probabilities outside [0, 1]"
    assert np.allclose(proba.sum(axis=1), 1.0), "class probabilities do not sum to 1"
    assert 0.0 < bundle["threshold"] <= 1.0


def test_bundle_handles_missing_numerics_and_unseen_categories(bundle, features, cfg):
    """The what-if form and any uploaded CSV will contain blanks and values the
    2014-2015 training window never saw. Graceful handling means a probability
    comes back, not an exception and not a silent zero.
    """
    row = features[cfg.FEATURES].head(1).copy()

    for col in cfg.NUMERIC_FEATURES:                 # every numeric blank at once
        row[col] = np.nan
    row["State"] = "Atlantis"                        # category absent from training
    row["SubCategory"] = "Teleporters"
    row["DiscountBand"] = "999%"

    proba = bundle["pipeline"].predict_proba(row)
    assert proba.shape == (1, 2)
    assert np.isfinite(proba).all(), "missing/unseen input produced a non-finite score"
    assert 0.0 <= proba[0, 1] <= 1.0


def test_single_row_and_batch_scoring_agree(bundle, features, cfg):
    """Guards against a preprocessing step that fits to the batch it is given —
    the kind of bug that makes the dashboard disagree with the test metrics."""
    sample = features[cfg.FEATURES].head(8)
    batch = bundle["pipeline"].predict_proba(sample)[:, 1]
    one_by_one = np.array(
        [bundle["pipeline"].predict_proba(sample.iloc[[i]])[0, 1] for i in range(len(sample))]
    )
    assert np.allclose(batch, one_by_one, atol=1e-9)


def test_experiment_log_records_a_reproducible_run(experiment_log, cfg):
    for key in ("generated_at", "seed", "raw_data_sha256", "split", "runs",
                "selected_model", "selection_metric"):
        assert key in experiment_log, f"experiment log is missing {key!r}"
    assert experiment_log["seed"] == cfg.SEED
    assert len(experiment_log["runs"]) >= 2, "nothing was compared"

    for run in experiment_log["runs"]:
        assert run["params"], f"{run['model']} logged no parameters"
        for split in ("validation", "test"):
            m = run[split]
            assert m["n"] > 0 and 0 <= m["pr_auc"] <= 1 and 0 <= m["recall"] <= 1
            tn, fp, fn, tp = (m["confusion"][k] for k in ("tn", "fp", "fn", "tp"))
            assert tn + fp + fn + tp == m["n"], f"{run['model']}/{split} confusion ≠ n"
            assert tp + fn == m["positives"]


def test_threshold_was_tuned_once_and_reused_on_test(experiment_log):
    """A threshold re-optimised on test would make the held-out score optimistic.
    Validation and test must be reported at the same cut-off."""
    for run in experiment_log["runs"]:
        assert run["validation"]["threshold"] == run["test"]["threshold"] == run["tuned_threshold"], (
            f"{run['model']} used different thresholds on validation and test"
        )


def test_selected_model_beats_every_baseline_on_test(experiment_log):
    """The comparison must be won, not assumed. Includes the one-variable
    discount rule, which is a genuinely strong incumbent on this data."""
    runs = {r["model"]: r for r in experiment_log["runs"]}
    winner = runs[experiment_log["selected_model"]]
    baselines = [r for r in runs.values() if "baseline" in r["kind"]]
    assert baselines, "no baseline was run"

    for b in baselines:
        assert winner["test"]["pr_auc"] > b["test"]["pr_auc"], (
            f"{winner['model']} ({winner['test']['pr_auc']:.4f}) does not beat "
            f"{b['model']} ({b['test']['pr_auc']:.4f}) on test PR-AUC"
        )
    assert winner["test"]["recall"] > 0.5, "winner misses more losses than it catches"


def test_naive_baseline_scores_about_the_base_rate(experiment_log, features, cfg):
    """A sanity anchor on the metric itself: a prior-rate predictor's average
    precision should sit near the positive class rate. If it does not, the
    metric plumbing is wrong and every other number is suspect.
    """
    runs = {r["model"]: r for r in experiment_log["runs"]}
    naive = runs.get("prior_rate_baseline")
    assert naive is not None, "the naive baseline is missing from the log"
    base_rate = features.loc[features["Split"] == "test", cfg.TARGET].mean()
    assert naive["test"]["pr_auc"] == pytest.approx(base_rate, abs=0.02), (
        f"prior-rate PR-AUC {naive['test']['pr_auc']:.4f} vs base rate {base_rate:.4f}"
    )


def test_subgroup_audit_carries_its_denominators(experiment_log, cfg):
    """A subgroup rate without its row count is not auditable, and thin cells
    must be marked rather than presented as findings."""
    audit = experiment_log["subgroup_audit_test"]
    assert audit, "no subgroup audit was recorded"
    assert {r["dimension"] for r in audit} == set(cfg.SUBGROUP_COLUMNS)

    for row in audit:
        assert row["rows"] > 0
        assert row["actual_losses"] <= row["rows"]
        assert row["missed_losses"] <= row["actual_losses"]
        if row["recall"] is not None:
            assert 0.0 <= row["recall"] <= 1.0
        assert isinstance(row["reliable"], bool)

    assert any(r["reliable"] for r in audit), "no subgroup was large enough to trust"
