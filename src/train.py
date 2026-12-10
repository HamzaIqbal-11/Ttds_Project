"""Train and compare margin-risk classifiers on a chronological holdout.

    python src/train.py
        outputs/features.parquet -> outputs/model_bundle.joblib
                                    outputs/experiment_log.json

Protocol
--------
Split      train 2014-2015 | val 2016 | test 2017, cut by order date in
           prepare.py so every consumer sees identical rows. No random split:
           the grain is time-ordered and a random cut would let the model see
           December while predicting January of the same year.

Preprocess Imputation, scaling and one-hot encoding live *inside* the
           Pipeline, so they are fitted on training rows only. Fitting an
           imputer or encoder on the full frame before splitting is the quiet
           version of leakage: validation statistics end up baked into the
           training features.

Compare    A prior-rate baseline and a one-variable discount rule (what the
           business already does by hand) against logistic regression and
           gradient boosting, all under the same preprocessing and splits.

Select     Winner chosen by validation average precision. Its decision
           threshold is tuned on validation only. The frozen winner is then
           scored once on test; the test set is never consulted before that.
"""

import json
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as C
from baselines import DiscountRuleClassifier


# ------------------------------------------------------------------- pipelines
def build_preprocessor():
    """Impute -> scale numerics, impute -> one-hot categoricals.

    `handle_unknown="ignore"` matters beyond tidiness: the what-if form and the
    2017 test rows both contain category values the 2014-2015 training data
    never saw, and the alternative is a crash at scoring time.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        # A literal "MISSING" level keeps absence as information rather than
        # folding it into the most common category.
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, C.NUMERIC_FEATURES),
         ("cat", categorical, C.CATEGORICAL_FEATURES)],
        remainder="drop",   # anything not declared a feature cannot slip in
        verbose_feature_names_out=False,
    )


def candidates():
    """(name, kind, pipeline) for every model in the comparison."""
    return [
        (
            "prior_rate_baseline", "naive baseline",
            Pipeline([("prep", build_preprocessor()),
                      ("clf", DummyClassifier(strategy="prior", random_state=C.SEED))]),
        ),
        (
            "discount_rule_baseline", "rule baseline",
            Pipeline([("clf", DiscountRuleClassifier())]),
        ),
        (
            "logistic_regression", "linear model",
            Pipeline([("prep", build_preprocessor()),
                      ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                                 random_state=C.SEED))]),
        ),
        (
            "hist_gradient_boosting", "stronger model",
            Pipeline([("prep", build_preprocessor()),
                      ("clf", HistGradientBoostingClassifier(
                          max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                          min_samples_leaf=20, l2_regularization=1.0,
                          early_stopping=False, class_weight="balanced",
                          random_state=C.SEED))]),
        ),
    ]


# --------------------------------------------------------------------- metrics
def metrics_at(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        # Average precision is the headline: with 18.7% positives, accuracy is
        # dominated by the negative class and a do-nothing model scores 81%.
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
    }


def tune_threshold(y_val, proba_val):
    """Pick the probability cut-off on validation data only.

    Swept over the observed probabilities rather than a fixed 0.5: with
    class_weight="balanced" the scores are deliberately not calibrated to the
    base rate, so 0.5 carries no special meaning. F1 is the objective because
    the operating cost of a false positive (an analyst reads one line) and a
    false negative (a loss ships unreviewed) are of the same order; the
    dashboard lets a user re-pick the cut-off under their own cost numbers.
    """
    grid = np.unique(np.round(np.quantile(proba_val, np.linspace(0.01, 0.99, 99)), 4))
    if len(grid) < 2:                      # constant-score models (dummy, rule)
        return 0.5
    scored = [(f1_score(y_val, (proba_val >= t).astype(int), zero_division=0), t) for t in grid]
    return float(max(scored)[1])


def subgroup_audit(frame, y_true, pred, columns, min_rows=25):
    """Per-subgroup error rates, with the denominator carried alongside.

    Reported for the frozen winner on the test split. Groups thinner than
    `min_rows` are kept but marked, because a 100%-recall cell built on four
    rows is noise that looks like a result.
    """
    rows = []
    for col in columns:
        for value, idx in frame.groupby(col, observed=True).groups.items():
            yt = y_true.loc[idx]
            yp = pred.loc[idx]
            tp = int(((yt == 1) & (yp == 1)).sum())
            fn = int(((yt == 1) & (yp == 0)).sum())
            fp = int(((yt == 0) & (yp == 1)).sum())
            rows.append({
                "dimension": col,
                "group": str(value),
                "rows": int(len(idx)),
                "actual_losses": int(yt.sum()),
                "flagged": int(yp.sum()),
                "recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
                "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
                "missed_losses": fn,
                "reliable": bool(len(idx) >= min_rows and yt.sum() >= 5),
            })
    return sorted(rows, key=lambda r: (r["dimension"], -r["rows"]))


# ------------------------------------------------------------------------ main
def main():
    if not C.FEATURES_PARQUET.exists():
        print(f"{C.FEATURES_PARQUET} not found — run `python src/prepare.py` first.",
              file=sys.stderr)
        return 1
    prepare_log = json.loads(C.PREPARE_LOG.read_text(encoding="utf-8"))

    df = pd.read_parquet(C.FEATURES_PARQUET)
    print(f"loaded {len(df)} rows x {len(df.columns)} columns")

    # Guard the feature list itself: a column on the leaky list must never be
    # reachable by a model, however the lists are later edited.
    overlap = sorted(set(C.FEATURES) & set(C.EXCLUDED_LEAKY))
    if overlap:
        print(f"leaky columns present in the feature list: {overlap}", file=sys.stderr)
        return 1

    parts = {p: df[df["Split"] == p].reset_index(drop=True) for p in ("train", "val", "test")}
    X = {p: parts[p][C.FEATURES] for p in parts}
    y = {p: parts[p][C.TARGET].astype(int) for p in parts}

    print("\nsplit (chronological, cut in prepare.py)")
    for p in ("train", "val", "test"):
        d = parts[p]["OrderDate"]
        print(f"  {p:<5} {len(parts[p]):>5} rows  {d.min().date()} .. {d.max().date()}  "
              f"loss rate {y[p].mean():.3%}")

    # ------------------------------------------------------------- comparison
    print("\ntraining candidates (fit on train, selected on val)")
    runs = []
    fitted = {}
    for name, kind, pipe in candidates():
        pipe.fit(X["train"], y["train"])
        fitted[name] = pipe

        proba_val = pipe.predict_proba(X["val"])[:, 1]
        threshold = tune_threshold(y["val"], proba_val)
        val = metrics_at(y["val"], proba_val, threshold)

        params = {k: v for k, v in pipe.named_steps["clf"].get_params().items()
                  if k not in ("random_state",)}
        if name == "discount_rule_baseline":
            params["fitted_threshold_"] = pipe.named_steps["clf"].threshold_

        runs.append({
            "model": name, "kind": kind, "params": params,
            "tuned_threshold": threshold, "validation": val, "test": None,
        })
        print(f"  {name:<24} val PR-AUC {val['pr_auc']:.4f}  "
              f"F1 {val['f1']:.4f}  precision {val['precision']:.4f}  "
              f"recall {val['recall']:.4f}  (thr {threshold:.4f})")

    # --------------------------------------------------- freeze, then test once
    winner = max(runs, key=lambda r: r["validation"]["pr_auc"])
    name = winner["model"]
    pipe = fitted[name]
    threshold = winner["tuned_threshold"]
    print(f"\nselected on validation: {name} (PR-AUC {winner['validation']['pr_auc']:.4f})")
    print("scoring the frozen model on the held-out test split (first and only look)")

    proba_test = pipe.predict_proba(X["test"])[:, 1]
    test = metrics_at(y["test"], proba_test, threshold)
    winner["test"] = test
    print(f"  test PR-AUC {test['pr_auc']:.4f}  F1 {test['f1']:.4f}  "
          f"precision {test['precision']:.4f}  recall {test['recall']:.4f}")

    # Baselines are also scored on test, for the dashboard's side-by-side view.
    # They were not used to choose anything, so this does not spend the holdout.
    for run in runs:
        if run["test"] is None:
            p = fitted[run["model"]].predict_proba(X["test"])[:, 1]
            run["test"] = metrics_at(y["test"], p, run["tuned_threshold"])

    best_baseline = max(
        (r for r in runs if "baseline" in r["kind"]),
        key=lambda r: r["test"]["pr_auc"],
    )
    lift = test["pr_auc"] - best_baseline["test"]["pr_auc"]
    print(f"  lift over best baseline ({best_baseline['model']}): "
          f"{lift:+.4f} PR-AUC")

    # ------------------------------------------------------------ error audit
    pred_test = pd.Series((proba_test >= threshold).astype(int), index=parts["test"].index)
    audit = subgroup_audit(parts["test"], y["test"], pred_test, C.SUBGROUP_COLUMNS)
    worst = [r for r in audit if r["reliable"] and r["recall"] is not None]
    worst.sort(key=lambda r: r["recall"])
    print("\nweakest reliable subgroups on test (by recall)")
    for r in worst[:5]:
        print(f"  {r['dimension']:<13} {r['group']:<24} recall {r['recall']:.3f}  "
              f"({r['actual_losses']} losses in {r['rows']} rows)")

    # ----------------------------------------------------------------- artefacts
    C.OUTPUTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    bundle = {
        "pipeline": pipe,
        "model_name": name,
        "threshold": threshold,
        "target": C.TARGET,
        "class_labels": {0: C.NEGATIVE_LABEL, 1: C.POSITIVE_LABEL},
        "numeric_features": C.NUMERIC_FEATURES,
        "categorical_features": C.CATEGORICAL_FEATURES,
        "features": C.FEATURES,
        "excluded_leaky": C.EXCLUDED_LEAKY,
        "categorical_levels": {
            col: sorted(parts["train"][col].dropna().astype(str).unique().tolist())
            for col in C.CATEGORICAL_FEATURES
        },
        "numeric_train_ranges": {
            col: [float(parts["train"][col].min()), float(parts["train"][col].max())]
            for col in C.NUMERIC_FEATURES
        },
        "split": {
            "strategy": "chronological, cut by OrderDate",
            "train_end": C.TRAIN_END, "val_end": C.VAL_END,
            "train_rows": int(len(parts["train"])),
            "val_rows": int(len(parts["val"])),
            "test_rows": int(len(parts["test"])),
            "train_max_date": str(parts["train"]["OrderDate"].max().date()),
            "val_min_date": str(parts["val"]["OrderDate"].min().date()),
            "test_min_date": str(parts["test"]["OrderDate"].min().date()),
        },
        "metrics": {"validation": winner["validation"], "test": test},
        "trained_at": stamp,
        "raw_data_sha256": prepare_log["raw_data_sha256"],
        "sklearn_version": __import__("sklearn").__version__,
        "seed": C.SEED,
    }
    joblib.dump(bundle, C.MODEL_BUNDLE)

    log = {
        "generated_at": stamp,
        "seed": C.SEED,
        "raw_data_sha256": prepare_log["raw_data_sha256"],
        "feature_table_rows": int(len(df)),
        "split": bundle["split"],
        "features": {"numeric": C.NUMERIC_FEATURES, "categorical": C.CATEGORICAL_FEATURES},
        "excluded_leaky": C.EXCLUDED_LEAKY,
        "selection_metric": "validation average precision (PR-AUC)",
        "selected_model": name,
        "lift_over_best_baseline_pr_auc": round(float(lift), 4),
        "best_baseline": best_baseline["model"],
        "runs": runs,
        "subgroup_audit_test": audit,
        "sklearn_version": bundle["sklearn_version"],
    }
    C.EXPERIMENT_LOG.write_text(json.dumps(log, indent=2), encoding="utf-8")

    print(f"\nwrote {C.MODEL_BUNDLE.relative_to(C.ROOT)}")
    print(f"wrote {C.EXPERIMENT_LOG.relative_to(C.ROOT)}  ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
