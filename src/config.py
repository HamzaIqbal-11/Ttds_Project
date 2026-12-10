"""Single source of truth for paths, seeds, splits, feature lists and contract bounds.

Every path is derived from this file's own location, so the repository runs from
any directory on any machine without edits. Nothing here reads the environment
or the current working directory.
"""

from pathlib import Path

# --------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_SOURCE = ROOT / "data" / "source"
OUTPUTS = ROOT / "outputs"

SOURCE_EXTRACT = DATA_SOURCE / "Sample - Superstore.csv"
FEATURES_PARQUET = OUTPUTS / "features.parquet"
PREPARE_LOG = OUTPUTS / "prepare_log.json"
MODEL_BUNDLE = OUTPUTS / "model_bundle.joblib"
EXPERIMENT_LOG = OUTPUTS / "experiment_log.json"

# The six normalised tables that prepare.py joins. Keyed by table name, with the
# primary key that must be unique and the foreign keys that must resolve.
RAW_TABLES = {
    "Fact_Sales": {"file": "Fact_Sales.csv", "pk": "SalesLineID"},
    "Dim_Customer": {"file": "Dim_Customer.csv", "pk": "CustomerKey"},
    "Dim_Product": {"file": "Dim_Product.csv", "pk": "ProductKey"},
    "Dim_Geography": {"file": "Dim_Geography.csv", "pk": "GeoKey"},
    "Dim_ShipMode": {"file": "Dim_ShipMode.csv", "pk": "ShipModeKey"},
    "Dim_Date": {"file": "Dim_Date.csv", "pk": "Date"},
}

# fact column -> (dimension table, dimension key)
FOREIGN_KEYS = {
    "CustomerKey": ("Dim_Customer", "CustomerKey"),
    "ProductKey": ("Dim_Product", "ProductKey"),
    "GeoKey": ("Dim_Geography", "GeoKey"),
    "ShipModeKey": ("Dim_ShipMode", "ShipModeKey"),
    "OrderDate": ("Dim_Date", "Date"),
}

# --------------------------------------------------------------------- seed
SEED = 42

# ----------------------------------------------------------- chronological split
# The grain is time-ordered (one order line, dated), so the holdout is cut by
# calendar date, never at random: a random split would let a model see December
# orders while predicting January of the same year, which is impossible at the
# real decision point. Boundaries are inclusive upper bounds.
TRAIN_END = "2015-12-31"   # train = 2014-01-01 .. 2015-12-31
VAL_END = "2016-12-31"     # val   = 2016-01-01 .. 2016-12-31
                           # test  = 2017-01-01 .. onwards

# --------------------------------------------------------------------- target
# Binary: did this order line lose money? Derived from Profit, which is
# therefore banned as a feature (see EXCLUDED_LEAKY).
TARGET = "IsLoss"
POSITIVE_LABEL = "loss-making"
NEGATIVE_LABEL = "profitable"

# ------------------------------------------------------------------- features
# Both lists hold only values a reviewer could actually know at the moment the
# order line is placed. See DATA_CONTRACT.md for the per-column justification.
NUMERIC_FEATURES = [
    "Sales",            # line revenue, booked at order time
    "Quantity",
    "Discount",
    "GrossSales",       # Sales / (1 - Discount): list price before discount
    "DiscountAmount",   # GrossSales - Sales: cash handed back
    "UnitPrice",        # GrossSales / Quantity
]

CATEGORICAL_FEATURES = [
    "Category",
    "SubCategory",
    "Segment",
    "Region",
    "State",
    "ShipMode",
    "DiscountBand",
    "OrderMonthName",
    "OrderQuarter",
    "IsWeekendOrder",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns that stay in features.parquet for auditing and dashboard charts but
# must never reach the model. Each entry records why, because "we dropped it"
# is not an answer anyone can check.
EXCLUDED_LEAKY = {
    "Profit": "the target is derived from it (IsLoss = Profit < 0) — direct label leakage",
    "ProfitMargin": "a monotone function of Profit — same leakage, one step removed",
    "ShipDate": "not known when the order is placed; only exists after fulfilment",
    "ShippingDays": "derived from ShipDate — future information at the decision point",
    "OrderYear": "the split variable; test years never appear in train, so the model "
                 "would be asked to extrapolate on a feature it cannot have learnt",
}

# Identifier / bookkeeping columns: not leaky, just not predictive.
NON_FEATURE_COLUMNS = [
    "SalesLineID", "OrderID", "OrderDate", "CustomerKey", "ProductKey",
    "GeoKey", "ShipModeKey", "CustomerID", "CustomerName", "ProductID",
    "ProductName", "City", "PostalCode", "Country", "Split",
]

# Subgroups offered in the dashboard's error-audit view.
SUBGROUP_COLUMNS = ["Category", "SubCategory", "Segment", "Region", "ShipMode", "DiscountBand"]

# ------------------------------------------------------- data contract bounds
# (column, inclusive low, inclusive high). None means "unbounded on that side".
# Checked by prepare.py and re-checked independently by the test suite.
NUMERIC_BOUNDS = {
    "Sales": (0.0, None),           # a sale line cannot be zero or negative revenue
    "Quantity": (1, 100),
    "Discount": (0.0, 1.0),
    "GrossSales": (0.0, None),
    "DiscountAmount": (0.0, None),
    "UnitPrice": (0.0, None),
    "ShippingDays": (0, 365),
}

# Columns where a literal 0 would be a silent stand-in for "unknown" rather than
# a real measurement, so it must be surfaced rather than imputed away.
SENTINEL_ZERO_FORBIDDEN = ["Sales", "GrossSales", "UnitPrice", "Quantity"]

REQUIRED_PARQUET_COLUMNS = sorted(set(
    FEATURES + [TARGET, "SalesLineID", "OrderID", "OrderDate", "Split", "Profit"]
))

# ------------------------------------------------------------- decision costs
# Defaults for the dashboard's cost slider. A flagged line costs an analyst a
# few minutes; a missed loss-making line costs the average loss it carries.
DEFAULT_REVIEW_COST = 3.0      # currency units to review one flagged line
DEFAULT_MISSED_LOSS_COST = 60.0  # average loss carried by an unflagged bad line
