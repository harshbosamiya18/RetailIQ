"""Download, read and combine the Online Retail II workbook.

No rows are removed or repaired here. Cleaning belongs to preprocessing.py,
so every later decision can be traced back to the untouched source.

Run:  python -m src.data_loader
"""
import hashlib
import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from config import settings

logger = logging.getLogger(__name__)


def sha256_of(path: Path) -> str:
    """File fingerprint, used to prove the raw data has not changed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset() -> Path:
    """Download and extract the workbook unless it is already present."""
    if settings.RAW_FILE.exists():
        logger.info("Raw file already present; skipping download.")
        return settings.RAW_FILE
    settings.RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = settings.RAW_DIR / "online_retail_ii.zip"
    logger.info("Downloading %s", settings.DATA_URL)
    with urllib.request.urlopen(settings.DATA_URL, timeout=120) as response, \
            archive.open("wb") as out:
        shutil.copyfileobj(response, out)
    with zipfile.ZipFile(archive) as zipped:
        zipped.extract(settings.RAW_FILE.name, settings.RAW_DIR)
    return settings.RAW_FILE


def standardise(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply consistent names and types to one sheet."""
    frame = frame.rename(columns=settings.COLUMN_MAP)
    missing = set(settings.REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    frame = frame.copy()
    # Codes are identifiers, not numbers ('C489449', '85123A').
    for column in ["InvoiceNo", "StockCode", "Description", "Country"]:
        frame[column] = frame[column].astype("string").str.strip()
    # 13085.0 -> '13085'; missing stays missing.
    frame["CustomerID"] = (pd.to_numeric(frame["CustomerID"], errors="coerce")
                           .astype("Int64").astype("string"))
    frame["Quantity"] = pd.to_numeric(frame["Quantity"], errors="coerce")
    frame["UnitPrice"] = pd.to_numeric(frame["UnitPrice"], errors="coerce")
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], errors="coerce")
    return frame


def load_workbook(path: Path) -> pd.DataFrame:
    """Read every sheet and record which sheet each row came from."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl",
                           dtype={"Invoice": str, "StockCode": str})
    frames = []
    for name, sheet in sheets.items():
        logger.info("Sheet %s: %s rows", name, f"{len(sheet):,}")
        frames.append(standardise(sheet).assign(SourceSheet=name))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    path = download_dataset()
    logger.info("SHA-256: %s", sha256_of(path))
    data = load_workbook(path)          # takes a few minutes
    settings.COMBINED_FILE.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(settings.COMBINED_FILE, index=False)
    logger.info("Saved %s rows to %s", f"{len(data):,}", settings.COMBINED_FILE)


if __name__ == "__main__":
    main()
