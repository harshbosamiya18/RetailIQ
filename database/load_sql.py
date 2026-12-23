"""Load sales into SQL Server. Create an empty database named RetailIQ first.
Run:  python -m database.load_sql   (edit SERVER if yours differs)
"""
import pandas as pd
from sqlalchemy import create_engine
from config import settings

SERVER = r"localhost\SQLEXPRESS"
engine = create_engine(f"mssql+pyodbc://@{SERVER}/RetailIQ?driver=ODBC+Driver+17+for+SQL+Server"
                       "&trusted_connection=yes", fast_executemany=True)
data = pd.read_parquet(settings.ROOT / "data" / "processed" / "sales.parquet")
data.to_sql("clean_transactions", engine, if_exists="replace", index=False, chunksize=10000)
print(f"Loaded {len(data):,} rows")
