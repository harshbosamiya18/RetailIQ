"""SHAP, hierarchical comparison, EDA tables and A/B sample size.
Run after the pipeline:  python -m src.extras
"""
import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import norm
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from config import settings

OUT = settings.REPORTS_DIR / "app"


def sample_size(p0, lift, alpha=0.05, power=0.8):
    """Customers needed per group to detect p0 -> p0 + lift (two-sided)."""
    p1, mean = p0 + lift, p0 + lift / 2
    top = (norm.ppf(1 - alpha / 2) * np.sqrt(2 * mean * (1 - mean))
           + norm.ppf(power) * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1)))
    return int(np.ceil((top / lift) ** 2))


def main():
    c = pd.read_parquet(OUT / "customers.parquet")
    models = joblib.load(settings.ROOT / "models" / "models.joblib")

    for name, model in models.items():
        X = c[list(model.feature_names_in_)]
        if hasattr(model, "estimators_"):          # tree ensembles
            values = np.asarray(shap.TreeExplainer(model).shap_values(X))
        else:                                      # linear or logistic
            linear, data = model, X
            if hasattr(model, "steps"):
                linear, data = model[-1], model[:-1].transform(X)
            values = np.asarray(shap.LinearExplainer(linear, data).shap_values(data))
        if values.ndim == 3:            # classifier: keep the "will buy" class
            values = values[:, :, 1]
        table = pd.DataFrame(values, columns=X.columns)
        table.abs().mean().rename_axis("feature").rename("mean_abs_shap").to_csv(
            OUT / f"shap_{name}_global.csv")
        table.assign(CustomerID=c.CustomerID).to_parquet(OUT / f"shap_{name}.parquet", index=False)

    Z = StandardScaler().fit_transform(
        np.log1p(c[["recency", "frequency", "monetary"]].clip(lower=0)))
    k = c.cluster.nunique()
    h = AgglomerativeClustering(n_clusters=k).fit_predict(Z)
    pd.DataFrame([{"k": k, "kmeans_silhouette": silhouette_score(Z, c.cluster),
                   "hierarchical_silhouette": silhouette_score(Z, h),
                   "agreement_adjusted_rand": adjusted_rand_score(c.cluster, h)}]).to_csv(
        OUT / "hierarchical.csv", index=False)

    s = pd.read_parquet(settings.ROOT / "data" / "processed" / "sales.parquet")
    orders = s.groupby("InvoiceNo").Revenue.sum()
    pd.DataFrame([{"average_order_value": orders.mean(), "median_order_value": orders.median(),
                   "repeat_customer_rate": (c.frequency > 1).mean()}]).to_csv(
        OUT / "eda_summary.csv", index=False)
    s.groupby("Description").Revenue.sum().nlargest(15).to_csv(OUT / "top_products.csv")
    s.groupby(s.InvoiceDate.dt.day_name()).Revenue.sum().rename_axis("day").to_csv(
        OUT / "weekday.csv")

    # Proposed experiment only. Baseline is the model's estimate for At Risk.
    risk = c[c.segment == "At Risk"]
    p0 = risk.buy_probability.mean()
    pd.DataFrame([{"segment": "At Risk", "available": len(risk), "baseline_rate": p0,
                   "minimum_lift": lift, "needed_per_group": sample_size(p0, lift),
                   "feasible": 2 * sample_size(p0, lift) <= len(risk)}
                  for lift in (0.05, 0.08, 0.10)]).to_csv(OUT / "ab_plan.csv", index=False)
    print("Extras saved to reports/app")


if __name__ == "__main__":
    main()
