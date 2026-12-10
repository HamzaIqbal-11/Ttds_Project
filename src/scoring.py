"""Turn user-supplied order lines into model-ready feature rows, and say what is
wrong with them before scoring.

Shared by both input paths in the dashboard — the what-if form and the CSV
upload — so a value typed into the form and the same value in a file are
validated identically and derived by the same arithmetic. Keeping this out of
app.py also makes it testable without starting a server.

The derived columns reproduce exactly the identities prepare.py enforces on the
training table (Sales = GrossSales x (1 - Discount), and so on). If they were
re-derived differently here, the model would be scored on inputs that do not
mean what its training data meant — a mismatch that produces confident
nonsense rather than an error.
"""

import numpy as np
import pandas as pd

import config as C

# What a caller must provide. Everything else in C.FEATURES is derived below.
REQUIRED_INPUT_COLUMNS = [
    "OrderDate", "Category", "SubCategory", "Segment", "Region", "State",
    "ShipMode", "Quantity", "UnitPrice", "Discount",
]

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]


def template_frame():
    """One example row, offered as a download so an uploaded CSV has a shape to
    match instead of being guessed at."""
    return pd.DataFrame([{
        "OrderDate": "2017-06-15", "Category": "Furniture", "SubCategory": "Chairs",
        "Segment": "Consumer", "Region": "West", "State": "California",
        "ShipMode": "Standard Class", "Quantity": 3, "UnitPrice": 120.0,
        "Discount": 0.20,
    }])


def derive_features(raw):
    """Add the derived columns and return a frame holding exactly C.FEATURES.

    Missing inputs are preserved as NaN rather than filled: the pipeline's
    imputer was fitted on training data and is the only thing entitled to
    choose a replacement value.
    """
    df = raw.copy()

    for col in ("Quantity", "UnitPrice", "Discount"):
        df[col] = pd.to_numeric(df.get(col), errors="coerce")
    dates = pd.to_datetime(df.get("OrderDate"), errors="coerce")

    df["GrossSales"] = df["UnitPrice"] * df["Quantity"]
    df["Sales"] = df["GrossSales"] * (1 - df["Discount"])
    df["DiscountAmount"] = df["GrossSales"] - df["Sales"]

    df["DiscountBand"] = pd.cut(
        df["Discount"],
        bins=[-np.inf, 0.0, 0.20, 0.40, np.inf],
        labels=["0%", "1-20%", "21-40%", ">40%"],
    ).astype("object")
    # pd.cut puts an exact 0.0 in the first bin via the -inf edge; anything
    # genuinely missing must stay missing rather than inherit a band.
    df.loc[df["Discount"].isna(), "DiscountBand"] = np.nan

    df["OrderMonthName"] = dates.dt.month.map(lambda m: MONTH_NAMES[int(m) - 1]
                                              if pd.notna(m) else np.nan)
    df["OrderQuarter"] = dates.dt.quarter.map(lambda q: f"Q{int(q)}"
                                              if pd.notna(q) else np.nan)
    df["IsWeekendOrder"] = dates.dt.weekday.map(
        lambda d: np.nan if pd.isna(d) else ("Yes" if d >= 5 else "No"))

    for col in C.FEATURES:
        if col not in df.columns:
            df[col] = np.nan
    return df[C.FEATURES]


def validate(raw, bundle):
    """Report everything questionable about the input without refusing to score.

    Returns (errors, warnings). An error means a required input is absent and
    the row will be scored on an imputed value; a warning means the value is
    outside what training saw, so the prediction is an extrapolation. Both are
    surfaced because a silently-accepted bad row is worse than a loud one.
    """
    errors, warnings = [], []

    absent = [c for c in REQUIRED_INPUT_COLUMNS if c not in raw.columns]
    if absent:
        errors.append(f"missing input column(s): {', '.join(absent)}")

    for col in [c for c in REQUIRED_INPUT_COLUMNS if c in raw.columns]:
        blanks = int(raw[col].isna().sum())
        if blanks:
            errors.append(f"{col}: {blanks} blank value(s) — the model will impute "
                          f"from training medians, so treat the score as weak")

    # Declared contract bounds, checked on the inputs a user controls directly.
    for col in ("Quantity", "Discount", "UnitPrice"):
        if col not in raw.columns:
            continue
        values = pd.to_numeric(raw[col], errors="coerce").dropna()
        low, high = C.NUMERIC_BOUNDS.get(col, (None, None))
        if low is not None and (values < low).any():
            errors.append(f"{col}: {int((values < low).sum())} value(s) below the "
                          f"contract minimum of {low}")
        if high is not None and (values > high).any():
            errors.append(f"{col}: {int((values > high).sum())} value(s) above the "
                          f"contract maximum of {high}")

    # Category values the training window never contained. One-hot encoding is
    # set to ignore these, so the row scores as if that field were blank.
    levels = bundle.get("categorical_levels", {})
    for col in ("Category", "SubCategory", "Segment", "Region", "State", "ShipMode"):
        if col not in raw.columns or col not in levels:
            continue
        unseen = sorted(set(raw[col].dropna().astype(str)) - set(levels[col]))
        if unseen:
            warnings.append(f"{col}: {', '.join(unseen[:5])}"
                            f"{' …' if len(unseen) > 5 else ''} never appeared in "
                            f"training ({C.TRAIN_END} and earlier) — encoded as unknown")

    # Numeric extrapolation beyond the training range.
    ranges = bundle.get("numeric_train_ranges", {})
    derived = derive_features(raw)
    for col, (lo, hi) in ranges.items():
        values = pd.to_numeric(derived[col], errors="coerce").dropna()
        if values.empty:
            continue
        if values.min() < lo or values.max() > hi:
            warnings.append(
                f"{col}: {values.min():,.2f}..{values.max():,.2f} falls outside the "
                f"training range {lo:,.2f}..{hi:,.2f} — extrapolation")

    return errors, warnings


def score(raw, bundle):
    """Validate, derive, and score. Returns (frame_with_scores, errors, warnings)."""
    errors, warnings = validate(raw, bundle)
    features = derive_features(raw)
    proba = bundle["pipeline"].predict_proba(features)[:, 1]
    threshold = bundle["threshold"]

    out = raw.copy()
    out["LossProbability"] = proba
    out["Decision"] = np.where(proba >= threshold,
                               f"flag for review ({C.POSITIVE_LABEL})",
                               f"pass ({C.NEGATIVE_LABEL})")
    return out, errors, warnings
