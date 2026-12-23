"""Label every raw row, then save sales and returns separately.

Each row gets exactly ONE category (the first rule it matches), so the
category counts always add up to the raw row count.

Run:  python -m src.preprocessing
"""
import pandas as pd

from config import settings

PROCESSED_DIR = settings.ROOT / "data" / "processed"

# Codes for fees, postage, discounts, samples and adjustments (upper case).
NON_PRODUCT_CODES = {"POST", "DOT", "M", "C2", "D", "S", "B", "CRUK",
                     "BANK CHARGES", "AMAZONFEE", "ADJUST", "ADJUST2"}
# Gift vouchers and test entries follow a prefix pattern.
NON_PRODUCT_PATTERN = r"^(?:GIFT_|TEST)"


def label_rows(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with RowCategory, Revenue and HasCustomerID columns."""
    columns = settings.REQUIRED_COLUMNS
    out = data.copy()

    # Duplicates are found on the original values, before any normalising.
    within = out.duplicated(subset=columns + ["SourceSheet"])
    across = pd.Series(False, index=out.index)
    across.loc[~within] = out.loc[~within].duplicated(subset=columns)

    out["StockCode"] = out["StockCode"].str.upper()     # '85123a' == '85123A'
    invoice = out["InvoiceNo"].fillna("").str.upper()
    code = out["StockCode"].fillna("")
    cancelled = invoice.str.startswith("C")

    rules = [  # order matters: first match wins
        ("duplicate_across_sheets", across),
        ("duplicate_within_sheet", within),
        ("accounting_adjustment", invoice.str.startswith("A")),
        ("non_product", code.isin(NON_PRODUCT_CODES)
                        | code.str.match(NON_PRODUCT_PATTERN)),
        ("return", cancelled & (out["Quantity"] < 0)),
        ("anomalous_cancellation", cancelled),
        ("non_positive_quantity", out["Quantity"] <= 0),
        ("non_positive_price", out["UnitPrice"] <= 0),
    ]
    out["RowCategory"] = "sale"
    unassigned = pd.Series(True, index=out.index)
    for name, mask in rules:
        chosen = unassigned & mask.fillna(False).astype(bool)
        out.loc[chosen, "RowCategory"] = name
        unassigned &= ~chosen

    out["Revenue"] = out["Quantity"] * out["UnitPrice"]  # negative for returns
    out["HasCustomerID"] = out["CustomerID"].notna()
    return out


def main() -> None:
    if not settings.COMBINED_FILE.exists():
        raise SystemExit("Run 'python -m src.data_loader' first.")
    labelled = label_rows(pd.read_parquet(settings.COMBINED_FILE))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    settings.REPORTS_DIR.mkdir(exist_ok=True)

    labelled.to_parquet(PROCESSED_DIR / "transactions_labelled.parquet", index=False)
    for category, filename in [("sale", "sales"), ("return", "returns")]:
        subset = labelled[labelled["RowCategory"] == category]
        subset.to_parquet(PROCESSED_DIR / f"{filename}.parquet", index=False)

    summary = labelled.groupby("RowCategory").agg(
        rows=("RowCategory", "size"), revenue_gbp=("Revenue", "sum")).round(2)
    summary.to_csv(settings.REPORTS_DIR / "cleaning_summary.csv")
    print(summary.to_string())
    print(f"\nTotal labelled: {summary['rows'].sum():,} of {len(labelled):,}")

    sales = labelled[labelled["RowCategory"] == "sale"]
    print(f"Sales rows without CustomerID: {(~sales['HasCustomerID']).sum():,}")

    # Codes kept as products but not starting with five digits: review these.
    odd = sales.loc[~sales["StockCode"].str.match(r"\d{5}"),
                    ["StockCode", "Description"]].drop_duplicates("StockCode")
    print(f"\nUnusual codes kept as sales ({len(odd)}):\n{odd.to_string(index=False)}")


if __name__ == "__main__":
    main()
