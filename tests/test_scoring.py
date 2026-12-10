"""Verification for the dashboard's input path (src/scoring.py).

Both dashboard inputs — the what-if form and the CSV upload — go through this
module, so these tests cover the interactive paths without starting a server.

The load-bearing test is `test_derivation_reproduces_the_training_table`: the
form derives GrossSales, DiscountBand and the calendar fields in Python, while
the training table derived them in DuckDB SQL. If the two drift apart, the model
is scored on inputs that do not mean what its training data meant — which
produces confident nonsense rather than a visible error.
"""

import numpy as np
import pandas as pd
import pytest

import scoring


@pytest.fixture(scope="module")
def raw_from_features(features, cfg):
    """Reconstruct the user-supplied inputs for real rows out of the feature table."""
    sample = features.sample(400, random_state=cfg.SEED).reset_index(drop=True)
    raw = sample[["OrderDate", "Category", "SubCategory", "Segment", "Region",
                  "State", "ShipMode", "Quantity", "UnitPrice", "Discount"]].copy()
    return raw, sample


def test_derive_features_returns_exactly_the_model_contract(cfg):
    out = scoring.derive_features(scoring.template_frame())
    assert list(out.columns) == cfg.FEATURES, (
        "derive_features must hand the pipeline its columns in the declared order"
    )
    assert len(out) == 1


def test_derivation_reproduces_the_training_table(raw_from_features, cfg):
    """The Python derivation and the SQL derivation must agree on real rows."""
    raw, expected = raw_from_features
    got = scoring.derive_features(raw)

    for col in ("GrossSales", "Sales", "DiscountAmount"):
        assert np.allclose(got[col], expected[col], rtol=1e-6, atol=1e-4), (
            f"{col} differs between scoring.py and the prepared table"
        )
    for col in ("DiscountBand", "OrderMonthName", "OrderQuarter", "IsWeekendOrder"):
        mismatches = int((got[col].astype(str) != expected[col].astype(str)).sum())
        assert mismatches == 0, f"{col} differs on {mismatches} of {len(raw)} rows"


@pytest.mark.parametrize("discount,band", [
    (0.0, "0%"), (0.01, "1-20%"), (0.20, "1-20%"),
    (0.21, "21-40%"), (0.40, "21-40%"), (0.41, ">40%"), (0.80, ">40%"),
])
def test_discount_band_edges_match_the_sql_definition(discount, band):
    """Band edges are inclusive on the upper bound, exactly as prepare.py's
    `Discount <= 0.20` CASE arms are. Off-by-one here would silently reclassify
    the 3,657 lines sitting at exactly 0.20."""
    raw = scoring.template_frame()
    raw["Discount"] = discount
    assert scoring.derive_features(raw)["DiscountBand"].iloc[0] == band


def test_blank_inputs_stay_missing_and_are_reported(bundle):
    """Absence must survive to the pipeline's imputer, not be papered over here,
    and the user must be told it happened."""
    raw = scoring.template_frame()
    raw.loc[0, "Quantity"] = np.nan
    raw.loc[0, "Discount"] = np.nan

    derived = scoring.derive_features(raw)
    assert derived["Quantity"].isna().all()
    assert derived["GrossSales"].isna().all(), "a blank quantity became a number"
    assert derived["DiscountBand"].isna().all(), "a blank discount inherited a band"

    errors, _ = scoring.validate(raw, bundle)
    assert any("Quantity" in e for e in errors)
    assert any("Discount" in e for e in errors)


def test_unseen_category_warns_but_still_scores(bundle):
    raw = scoring.template_frame()
    raw["State"] = "Atlantis"
    raw["SubCategory"] = "Teleporters"

    _, warnings = scoring.validate(raw, bundle)
    assert any("State" in w for w in warnings)
    assert any("SubCategory" in w for w in warnings)

    scored, _, _ = scoring.score(raw, bundle)
    assert np.isfinite(scored["LossProbability"]).all()
    assert 0.0 <= scored["LossProbability"].iloc[0] <= 1.0


def test_out_of_contract_values_are_reported(bundle, cfg):
    raw = scoring.template_frame()
    raw["Discount"] = 1.5                     # above the contract maximum of 1.0
    raw["Quantity"] = 0                       # below the contract minimum of 1
    errors, _ = scoring.validate(raw, bundle)

    assert any("Discount" in e and "maximum" in e for e in errors)
    assert any("Quantity" in e and "minimum" in e for e in errors)


def test_extrapolation_beyond_the_training_range_is_warned(bundle):
    raw = scoring.template_frame()
    raw["UnitPrice"] = 99_000.0               # far above any training unit price
    _, warnings = scoring.validate(raw, bundle)
    assert any("extrapolation" in w for w in warnings)


def test_decision_label_follows_the_frozen_threshold(bundle, features, cfg):
    """The dashboard's verdict must come from the bundle's operating point, not a
    hardcoded 0.5."""
    raw = features.sample(200, random_state=cfg.SEED)[
        scoring.REQUIRED_INPUT_COLUMNS].reset_index(drop=True)
    scored, _, _ = scoring.score(raw, bundle)

    flagged = scored["Decision"].str.startswith("flag")
    assert (flagged == (scored["LossProbability"] >= bundle["threshold"])).all()
    assert scored["Decision"].str.contains(cfg.POSITIVE_LABEL).any() or \
        scored["Decision"].str.contains(cfg.NEGATIVE_LABEL).any()


def test_template_csv_is_itself_scoreable(bundle):
    """The template offered for download must survive a round trip through the
    uploader, or the first thing a user tries will fail."""
    csv = scoring.template_frame().to_csv(index=False)
    reread = pd.read_csv(pd.io.common.StringIO(csv))

    assert list(reread.columns) == scoring.REQUIRED_INPUT_COLUMNS
    errors, _ = scoring.validate(reread, bundle)
    assert not errors, f"the template does not satisfy its own contract: {errors}"

    scored, _, _ = scoring.score(reread, bundle)
    assert np.isfinite(scored["LossProbability"]).all()
