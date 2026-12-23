"""Unit tests on tiny hand-made rows (test fixtures, not project results)."""
import pandas as pd
import pytest

from src.data_loader import load_workbook, standardise
from src.validation import profile


def raw_rows() -> pd.DataFrame:
    return pd.DataFrame({
        "Invoice": ["100001", "100001", "C100002"],
        "StockCode": ["85123A", "85123A", "POST"],
        "Description": ["ITEM", "ITEM", "POSTAGE"],
        "Quantity": [2, 2, -1],
        "InvoiceDate": ["2010-12-01"] * 3,
        "Price": [1.5, 1.5, 0.0],
        "Customer ID": [13085.0, 13085.0, None],
        "Country": ["France"] * 3,
    })


def test_standardise_names_and_ids():
    result = standardise(raw_rows())
    assert {"InvoiceNo", "UnitPrice", "CustomerID"} <= set(result.columns)
    assert result["CustomerID"].iloc[0] == "13085"
    assert pd.isna(result["CustomerID"].iloc[2])


def test_missing_column_raises():
    with pytest.raises(ValueError):
        standardise(raw_rows().drop(columns="Price"))


def test_profile_counts(tmp_path):
    path = tmp_path / "fixture.xlsx"
    with pd.ExcelWriter(path) as writer:
        raw_rows().to_excel(writer, sheet_name="a", index=False)
        raw_rows().to_excel(writer, sheet_name="b", index=False)
    report = profile(load_workbook(path))
    assert report["rows"] == 6
    assert report["duplicates_within_sheet"] == 2
    assert report["duplicates_across_sheets"] == 2
    assert report["cancellation_rows"] == 2
