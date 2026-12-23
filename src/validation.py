"""Profile the combined data and write a data quality report. Changes nothing.

Run:  python -m src.validation
"""
import json

import pandas as pd

from config import settings


def profile(data: pd.DataFrame) -> dict:
    """Count data quality conditions. Categories can overlap."""
    columns = settings.REQUIRED_COLUMNS
    invoice = data["InvoiceNo"].fillna("").str.upper()
    cancelled = invoice.str.startswith("C")

    # A repeat within one sheet is different from a row present in both sheets.
    within = data.duplicated(subset=columns + ["SourceSheet"])
    across = data[~within].duplicated(subset=columns)

    # Product codes normally begin with five digits; others need manual review.
    unusual = ~data["StockCode"].fillna("").str.match(r"\d{5}")

    return {
        "rows": len(data),
        "rows_per_sheet": data["SourceSheet"].value_counts().to_dict(),
        "dtypes": data.dtypes.astype(str).to_dict(),
        "missing_values": data[columns].isna().sum().to_dict(),
        "duplicates_within_sheet": int(within.sum()),
        "duplicates_across_sheets": int(across.sum()),
        "cancellation_rows": int(cancelled.sum()),
        "a_prefixed_invoice_rows": int(invoice.str.startswith("A").sum()),
        "nonpositive_qty_not_cancelled": int(((data["Quantity"] <= 0) & ~cancelled).sum()),
        "positive_qty_cancelled": int(((data["Quantity"] > 0) & cancelled).sum()),
        "zero_price_rows": int((data["UnitPrice"] == 0).sum()),
        "negative_price_rows": int((data["UnitPrice"] < 0).sum()),
        "unusual_stockcodes": data.loc[unusual, "StockCode"].value_counts().head(30).to_dict(),
        "date_min": str(data["InvoiceDate"].min()),
        "date_max": str(data["InvoiceDate"].max()),
        "unique_customers": int(data["CustomerID"].nunique()),
        "unique_invoices": int(data["InvoiceNo"].nunique()),
        "unique_products": int(data["StockCode"].nunique()),
        "unique_countries": int(data["Country"].nunique()),
    }


def main() -> None:
    if not settings.COMBINED_FILE.exists():
        raise SystemExit("Run 'python -m src.data_loader' first.")
    report = profile(pd.read_parquet(settings.COMBINED_FILE))
    settings.REPORTS_DIR.mkdir(exist_ok=True)
    text = json.dumps(report, indent=2, default=int)
    (settings.REPORTS_DIR / "data_quality_report.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
