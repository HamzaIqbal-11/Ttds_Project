"""Join the six normalised tables into one analysis-ready table, with the join
validated rather than assumed.

    python src/prepare.py
        data/raw/*.csv  ->  outputs/features.parquet
                            outputs/prepare_log.json

The transformation itself is DuckDB SQL (CTEs over the star schema). Around it
sit the checks that make the join trustworthy:

  * every declared primary key is unique before it is joined on;
  * every foreign key in the fact resolves to exactly one dimension row
    (counted by anti-join, not hoped for);
  * the joined row count equals the fact row count — a LEFT JOIN onto a
    non-unique dimension would silently fan rows out, and that is the single
    most common way a "working" pipeline starts reporting inflated totals;
  * declared numeric bounds hold, and columns where 0 would really mean
    "unknown" contain no zeros.

Nothing is imputed here. Missing values stay missing so the modelling step can
decide how to handle them on training data only; filling them in at this layer
would quietly leak test-set information into the feature table.
"""

import hashlib
import json
import sys

import duckdb
import pandas as pd

import config as C


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def raw_data_hash():
    """One hash over all six raw tables, so a run can be tied to its input bytes.

    Files are hashed in sorted name order and their individual digests are
    folded into a single digest, which makes the result independent of
    filesystem ordering.
    """
    parts = []
    for name in sorted(C.RAW_TABLES):
        path = C.DATA_RAW / C.RAW_TABLES[name]["file"]
        parts.append(f"{name}:{sha256_of(path)}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


class CheckLog:
    """Collects contract results so the log records what was checked, not just
    that the script exited zero."""

    def __init__(self):
        self.checks = []

    def record(self, name, passed, detail):
        self.checks.append({"check": name, "passed": bool(passed), "detail": detail})
        print(f"  [{'PASS' if passed else 'FAIL':4}] {name}: {detail}")

    @property
    def failures(self):
        return [c for c in self.checks if not c["passed"]]


def register_raw(con):
    """Expose each CSV as a DuckDB view and return its row count."""
    counts = {}
    for name, spec in C.RAW_TABLES.items():
        path = (C.DATA_RAW / spec["file"]).as_posix()
        con.execute(
            f'CREATE OR REPLACE VIEW raw_{name} AS '
            f"SELECT * FROM read_csv_auto('{path}', header=true)"
        )
        counts[name] = con.execute(f"SELECT COUNT(*) FROM raw_{name}").fetchone()[0]
    return counts


def check_primary_keys(con, log):
    for name, spec in C.RAW_TABLES.items():
        pk = spec["pk"]
        total, distinct, nulls = con.execute(f'''
            SELECT COUNT(*), COUNT(DISTINCT "{pk}"), COUNT(*) - COUNT("{pk}")
            FROM raw_{name}
        ''').fetchone()
        log.record(
            f"pk_unique[{name}.{pk}]",
            total == distinct and nulls == 0,
            f"{total} rows, {distinct} distinct, {nulls} null",
        )


def check_foreign_keys(con, log):
    """Count fact rows whose key finds no dimension row, and dimension rows the
    fact never references. Orphan keys must be zero; unused dimension rows are
    reported but allowed (Dim_Date deliberately spans whole calendar years)."""
    for fk, (dim, dim_key) in C.FOREIGN_KEYS.items():
        orphans = con.execute(f'''
            SELECT COUNT(*) FROM raw_Fact_Sales f
            LEFT JOIN raw_{dim} d ON f."{fk}" = d."{dim_key}"
            WHERE d."{dim_key}" IS NULL
        ''').fetchone()[0]
        unused = con.execute(f'''
            SELECT COUNT(*) FROM raw_{dim} d
            WHERE NOT EXISTS (
                SELECT 1 FROM raw_Fact_Sales f WHERE f."{fk}" = d."{dim_key}"
            )
        ''').fetchone()[0]
        log.record(
            f"fk_resolves[Fact_Sales.{fk} -> {dim}.{dim_key}]",
            orphans == 0,
            f"{orphans} orphan fact rows, {unused} unreferenced {dim} rows",
        )


JOIN_SQL = """
WITH joined AS (
    SELECT
        f.SalesLineID, f.OrderID, f.OrderDate, f.ShipDate,
        f.CustomerKey, f.ProductKey, f.GeoKey, f.ShipModeKey,
        f.Sales, f.Quantity, f.Discount, f.Profit,
        f.GrossSales, f.DiscountAmount, f.ShippingDays,
        c.CustomerID, c.CustomerName, c.Segment,
        p.ProductID, p.Category, p.SubCategory, p.ProductName,
        g.Country, g.Region, g.State, g.City, g.PostalCode,
        s.ShipMode,
        d.Year       AS OrderYear,
        d.Quarter    AS OrderQuarter,
        d.MonthName  AS OrderMonthName,
        d.MonthNo    AS OrderMonthNo,
        d.MonthStart AS MonthStart,
        d.IsWeekend  AS IsWeekendFlag
    FROM raw_Fact_Sales f
    LEFT JOIN raw_Dim_Customer  c ON f.CustomerKey  = c.CustomerKey
    LEFT JOIN raw_Dim_Product   p ON f.ProductKey   = p.ProductKey
    LEFT JOIN raw_Dim_Geography g ON f.GeoKey       = g.GeoKey
    LEFT JOIN raw_Dim_ShipMode  s ON f.ShipModeKey  = s.ShipModeKey
    LEFT JOIN raw_Dim_Date      d ON f.OrderDate    = d."Date"
),
engineered AS (
    SELECT
        *,
        -- List price per unit. NULL (not 0) when Quantity is absent, so a bad
        -- row stays visible instead of turning into a plausible-looking zero.
        CASE WHEN Quantity > 0 THEN GrossSales / Quantity END AS UnitPrice,
        -- Discount is spiky rather than continuous (60% of lines sit at exactly
        -- 0.0 or 0.2), so a banded copy gives the linear model a shape it can
        -- actually use and gives the what-if form a readable control.
        CASE
            WHEN Discount IS NULL   THEN NULL
            WHEN Discount = 0       THEN '0%'
            WHEN Discount <= 0.20   THEN '1-20%'
            WHEN Discount <= 0.40   THEN '21-40%'
            ELSE '>40%'
        END AS DiscountBand,
        CASE WHEN IsWeekendFlag = 1 THEN 'Yes' ELSE 'No' END AS IsWeekendOrder,
        -- Target. Profit itself is banned downstream; see config.EXCLUDED_LEAKY.
        CASE WHEN Profit < 0 THEN 1 ELSE 0 END AS IsLoss,
        CASE WHEN Sales > 0 THEN Profit / Sales END AS ProfitMargin,
        -- Chronological holdout, cut by calendar date at prepare time so every
        -- downstream consumer (training, tests, dashboard) sees the same split.
        CASE
            WHEN OrderDate <= DATE '{train_end}' THEN 'train'
            WHEN OrderDate <= DATE '{val_end}'   THEN 'val'
            ELSE 'test'
        END AS Split
    FROM joined
)
SELECT * FROM engineered
ORDER BY OrderDate, SalesLineID
"""


def check_bounds(df, log):
    for col, (low, high) in C.NUMERIC_BOUNDS.items():
        if col not in df.columns:
            log.record(f"bounds[{col}]", False, "column missing from feature table")
            continue
        series = df[col]
        present = series.dropna()
        below = int((present < low).sum()) if low is not None else 0
        above = int((present > high).sum()) if high is not None else 0
        log.record(
            f"bounds[{col}]",
            below == 0 and above == 0,
            f"range [{present.min():.4g}, {present.max():.4g}] vs "
            f"[{low}, {high}] | {below} below, {above} above",
        )


def check_sentinel_zeros(df, log):
    """A zero in these columns would be a stand-in for "unknown", not a reading.

    The contract forbids silent zero-filling, so the only honest outcome is that
    these columns contain no zeros at all."""
    for col in C.SENTINEL_ZERO_FORBIDDEN:
        zeros = int((df[col] == 0).sum())
        log.record(f"no_sentinel_zero[{col}]", zeros == 0, f"{zeros} zero values")


def check_split(df, log):
    bounds = {}
    for part in ("train", "val", "test"):
        sub = df.loc[df["Split"] == part, "OrderDate"]
        bounds[part] = {
            "rows": int(len(sub)),
            "min": str(sub.min().date()) if len(sub) else None,
            "max": str(sub.max().date()) if len(sub) else None,
            "loss_rate": round(float(df.loc[df["Split"] == part, C.TARGET].mean()), 4)
            if len(sub) else None,
        }

    ordered = (
        bounds["train"]["max"] < bounds["val"]["min"] < bounds["val"]["max"] < bounds["test"]["min"]
    )
    log.record(
        "split_chronological",
        ordered,
        f"train<= {bounds['train']['max']} | val {bounds['val']['min']}..{bounds['val']['max']} "
        f"| test {bounds['test']['min']}..{bounds['test']['max']}",
    )
    log.record(
        "split_all_non_empty",
        all(bounds[p]["rows"] > 0 for p in bounds),
        ", ".join(f"{p}={bounds[p]['rows']}" for p in bounds),
    )
    return bounds


def main():
    print(f"repository root: {C.ROOT}")
    missing = [
        spec["file"] for spec in C.RAW_TABLES.values()
        if not (C.DATA_RAW / spec["file"]).exists()
    ]
    if missing:
        print(f"missing raw tables in {C.DATA_RAW}: {missing}", file=sys.stderr)
        print("run `python src/make_raw.py` to rebuild them from data/source/.", file=sys.stderr)
        return 1

    C.OUTPUTS.mkdir(parents=True, exist_ok=True)
    log = CheckLog()
    con = duckdb.connect()

    print("\n1. raw tables")
    raw_counts = register_raw(con)
    for name, n in raw_counts.items():
        print(f"  {name:<16} {n:>6} rows")

    print("\n2. primary keys")
    check_primary_keys(con, log)

    print("\n3. foreign keys")
    check_foreign_keys(con, log)

    print("\n4. join")
    sql = JOIN_SQL.format(train_end=C.TRAIN_END, val_end=C.VAL_END)
    df = con.execute(sql).fetchdf()
    fact_rows = raw_counts["Fact_Sales"]
    log.record(
        "join_no_fanout", len(df) == fact_rows,
        f"{fact_rows} fact rows -> {len(df)} joined rows",
    )
    # A LEFT JOIN cannot drop rows, but it can leave dimension columns NULL if a
    # key failed to match. Checked per column so a single bad dimension is named.
    for col in ("Segment", "Category", "Region", "ShipMode", "OrderMonthName"):
        nulls = int(df[col].isna().sum())
        log.record(f"join_resolved[{col}]", nulls == 0, f"{nulls} unresolved rows")

    print("\n5. bounds and sentinels")
    check_bounds(df, log)
    check_sentinel_zeros(df, log)

    print("\n6. split")
    split_bounds = check_split(df, log)

    print("\n7. target and missingness")
    loss_rate = float(df[C.TARGET].mean())
    log.record(
        "target_binary",
        set(df[C.TARGET].unique()) <= {0, 1},
        f"values {sorted(df[C.TARGET].unique())}, loss rate {loss_rate:.3%}",
    )
    log.record(
        "target_not_degenerate",
        0.01 < loss_rate < 0.99,
        f"{int(df[C.TARGET].sum())} of {len(df)} lines are loss-making",
    )
    missingness = {
        col: int(df[col].isna().sum()) for col in df.columns if int(df[col].isna().sum()) > 0
    }
    print(f"  columns with missing values: {missingness or 'none'}")

    print("\n8. required columns present")
    absent = [c for c in C.REQUIRED_PARQUET_COLUMNS if c not in df.columns]
    log.record("required_columns", not absent, f"missing {absent}" if absent else
               f"all {len(C.REQUIRED_PARQUET_COLUMNS)} present")

    # ------------------------------------------------------------------ emit
    df.to_parquet(C.FEATURES_PARQUET, index=False)

    record = {
        "raw_data_sha256": raw_data_hash(),
        "train_end": C.TRAIN_END,
        "val_end": C.VAL_END,
        "grain": "one Superstore order line (SalesLineID)",
        "row_reconciliation": {
            "raw_fact_rows": fact_rows,
            "post_join_rows": int(len(df)),
            "post_cleaning_rows": int(len(df)),
            "rows_dropped": 0,
            "note": "no row is dropped; failed contract checks raise instead of "
                    "silently filtering, so a vanished row can never pass unnoticed",
        },
        "raw_table_rows": raw_counts,
        "distinct_orders": int(df["OrderID"].nunique()),
        "target": {"column": C.TARGET, "positive_rate": round(loss_rate, 4)},
        "splits": split_bounds,
        "missing_values_by_column": missingness,
        "columns": list(df.columns),
        "checks": log.checks,
        "checks_passed": len(log.checks) - len(log.failures),
        "checks_total": len(log.checks),
    }
    C.PREPARE_LOG.write_text(json.dumps(record, indent=2), encoding="utf-8")

    print(f"\nwrote {C.FEATURES_PARQUET.relative_to(C.ROOT)}  "
          f"({len(df)} rows x {len(df.columns)} cols)")
    print(f"wrote {C.PREPARE_LOG.relative_to(C.ROOT)}")
    print(f"contract: {record['checks_passed']}/{record['checks_total']} checks passed")

    if log.failures:
        print("\ncontract violated — refusing to present this table as clean:",
              file=sys.stderr)
        for c in log.failures:
            print(f"  {c['check']}: {c['detail']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
