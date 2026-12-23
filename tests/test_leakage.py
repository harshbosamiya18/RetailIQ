import pandas as pd
from src.pipeline import features


def test_features_ignore_data_after_cutoff():
    tx = pd.DataFrame({"CustomerID": ["1", "1"], "InvoiceNo": ["a", "b"],
                       "StockCode": ["x", "y"], "Revenue": [10.0, 999.0],
                       "InvoiceDate": pd.to_datetime(["2011-01-01", "2011-07-01"])})
    cutoff = pd.Timestamp("2011-06-01")
    pd.testing.assert_frame_equal(features(tx, cutoff), features(tx.iloc[:1], cutoff))
