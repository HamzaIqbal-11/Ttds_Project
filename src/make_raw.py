"""Provenance step: normalise the public Superstore extract into six tables.

This script is NOT part of the three-command quickstart. The six tables it
writes are already committed under data/raw/, so prepare.py runs straight away.
It is kept in the repository so the chain back to the original public file is
reproducible and auditable rather than asserted:

    data/source/Sample - Superstore.csv   (one wide 21-column extract)
        -> data/raw/Fact_Sales.csv + five conformed dimensions

Run it only to regenerate data/raw/ from scratch:

    python src/make_raw.py

Surrogate integer keys are minted here instead of reusing the natural keys,
because Superstore's natural keys are not clean: the same `Product ID` appears
against different `Product Name` values, which would silently fan out a
many-to-one join into many-to-many. The product key therefore interns the full
(id, category, sub-category, name) tuple. Row order of the source is preserved,
so keys are deterministic across runs.
"""

import csv
import sys
from datetime import date, datetime, timedelta

from config import DATA_RAW, SOURCE_EXTRACT

MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def read_source(path):
    """Read the extract, tolerating the cp1252 bytes these exports usually carry."""
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(path, newline="", encoding=enc) as fh:
                return list(csv.DictReader(fh)), enc
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"could not decode {path}")


def parse_date(text):
    for fmt in ("%m/%d/%Y", "%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unparsable date: {text!r}")


def write_csv(name, header, rows):
    path = DATA_RAW / name
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  {name:<22} {len(rows):>6} rows")


def main():
    if not SOURCE_EXTRACT.exists():
        print(f"source extract not found: {SOURCE_EXTRACT}", file=sys.stderr)
        print("data/raw/ is already committed; this script is only needed to "
              "regenerate it.", file=sys.stderr)
        return 1

    rows, enc = read_source(SOURCE_EXTRACT)
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    print(f"source: {len(rows)} rows (decoded as {enc})\n")

    cust_key, cust_rows = {}, []
    prod_key, prod_rows = {}, []
    geo_key, geo_rows = {}, []
    ship_key, ship_rows = {}, []
    fact = []
    min_date, max_date = date.max, date.min

    for r in rows:
        ck = (r["Customer ID"].strip(), r["Customer Name"].strip(), r["Segment"].strip())
        if ck not in cust_key:
            cust_key[ck] = len(cust_key) + 1
            cust_rows.append([cust_key[ck], *ck])

        # Product ID alone is not unique -> intern the whole descriptive tuple.
        pk = (r["Product ID"].strip(), r["Category"].strip(),
              r["Sub-Category"].strip(), r["Product Name"].strip())
        if pk not in prod_key:
            prod_key[pk] = len(prod_key) + 1
            prod_rows.append([prod_key[pk], *pk])

        gk = (r["Country"].strip(), r["Region"].strip(), r["State"].strip(),
              r["City"].strip(), r["Postal Code"].strip())
        if gk not in geo_key:
            geo_key[gk] = len(geo_key) + 1
            geo_rows.append([geo_key[gk], *gk, f"{gk[3]}, {gk[2]}"])

        sk = r["Ship Mode"].strip()
        if sk not in ship_key:
            ship_key[sk] = len(ship_key) + 1
            # Sort order puts the modes on a real speed scale, not alphabetical.
            speed = {"Same Day": 1, "First Class": 2, "Second Class": 3, "Standard Class": 4}
            ship_rows.append([ship_key[sk], sk, speed.get(sk, 99)])

        od, sd = parse_date(r["Order Date"]), parse_date(r["Ship Date"])
        min_date, max_date = min(min_date, od), max(max_date, od)

        sales = float(r["Sales"])
        disc = float(r["Discount"])
        # List price before the discount; lets the pipeline quantify discount cost.
        gross = sales / (1 - disc) if disc < 1 else sales

        fact.append([
            int(r["Row ID"]), r["Order ID"].strip(), od.isoformat(), sd.isoformat(),
            cust_key[ck], prod_key[pk], geo_key[gk], ship_key[sk],
            round(sales, 4), int(r["Quantity"]), disc, round(float(r["Profit"]), 4),
            round(gross, 4), round(gross - sales, 4), (sd - od).days,
        ])

    # Contiguous calendar over whole years, so year-over-year comparisons in the
    # dashboard never straddle a partial year.
    date_rows = []
    d, end = date(min_date.year, 1, 1), date(max_date.year, 12, 31)
    while d <= end:
        date_rows.append([
            d.isoformat(),
            # First of the month as a real date, so monthly charts get a
            # continuous time axis instead of 48 unordered text categories.
            date(d.year, d.month, 1).isoformat(),
            d.year, f"Q{(d.month - 1) // 3 + 1}", d.year * 10 + (d.month - 1) // 3 + 1,
            d.month, MONTHS[d.month - 1], MONTHS[d.month - 1][:3],
            f"{MONTHS[d.month - 1][:3]} {d.year}", d.year * 100 + d.month,
            d.day, d.weekday() + 1, DAYS[d.weekday()],
            1 if d.weekday() >= 5 else 0, d.timetuple().tm_yday,
        ])
        d += timedelta(days=1)

    print(f"writing to {DATA_RAW}\n")
    write_csv("Dim_Date.csv",
              ["Date", "MonthStart", "Year", "Quarter", "QuarterSort", "MonthNo",
               "MonthName", "MonthShort", "MonthYear", "MonthYearSort", "DayOfMonth",
               "WeekdayNo", "WeekdayName", "IsWeekend", "DayOfYear"], date_rows)
    write_csv("Dim_Customer.csv",
              ["CustomerKey", "CustomerID", "CustomerName", "Segment"], cust_rows)
    write_csv("Dim_Product.csv",
              ["ProductKey", "ProductID", "Category", "SubCategory", "ProductName"], prod_rows)
    write_csv("Dim_Geography.csv",
              ["GeoKey", "Country", "Region", "State", "City", "PostalCode", "CityState"], geo_rows)
    write_csv("Dim_ShipMode.csv",
              ["ShipModeKey", "ShipMode", "ShipModeSort"], ship_rows)
    write_csv("Fact_Sales.csv",
              ["SalesLineID", "OrderID", "OrderDate", "ShipDate", "CustomerKey",
               "ProductKey", "GeoKey", "ShipModeKey", "Sales", "Quantity", "Discount",
               "Profit", "GrossSales", "DiscountAmount", "ShippingDays"], fact)

    tot_sales = sum(r[8] for r in fact)
    tot_profit = sum(r[11] for r in fact)
    print(f"\ncalendar : {date(min_date.year, 1, 1)} -> {end}")
    print(f"orders   : {len({r[1] for r in fact}):,}")
    print(f"sales    : {tot_sales:,.2f}")
    print(f"profit   : {tot_profit:,.2f}  (margin {tot_profit / tot_sales:.2%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
