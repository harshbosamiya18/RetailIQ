"""Central paths and dataset constants, so no other module hardcodes them."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
REPORTS_DIR = ROOT / "reports"

DATA_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
RAW_FILE = RAW_DIR / "online_retail_II.xlsx"
COMBINED_FILE = INTERIM_DIR / "transactions_combined.parquet"

# Workbook headers differ from the names on the UCI page; map to one convention.
COLUMN_MAP = {"Invoice": "InvoiceNo", "Price": "UnitPrice", "Customer ID": "CustomerID"}
REQUIRED_COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity",
                    "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
