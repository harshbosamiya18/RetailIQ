"""Statistics, features, segments, models, recommender and forecasts.
Run after preprocessing:  python -m src.pipeline
"""
import joblib
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.cluster import KMeans
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score, silhouette_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import settings

OUT = settings.REPORTS_DIR / "app"
DAYS = pd.Timedelta(days=90)
SEED = 42


def features(tx, cutoff):
    """Customer features using ONLY rows before the cutoff (no leakage)."""
    past = tx[tx.InvoiceDate < cutoff]
    buys = past[past.Revenue > 0]
    g = buys.groupby("CustomerID")
    f = pd.DataFrame({
        "recency": (cutoff - g.InvoiceDate.max()).dt.days,
        "tenure": (cutoff - g.InvoiceDate.min()).dt.days,
        "frequency": g.InvoiceNo.nunique(),
        "products": g.StockCode.nunique()})
    f["monetary"] = past.groupby("CustomerID").Revenue.sum().reindex(f.index)
    f["avg_order"] = g.Revenue.sum() / f.frequency
    f["interval"] = (f.tenure - f.recency) / (f.frequency - 1).clip(lower=1)
    recent = past[past.InvoiceDate >= cutoff - DAYS]
    f["revenue_90d"] = recent.groupby("CustomerID").Revenue.sum().reindex(f.index).fillna(0)
    return f


def snapshot(tx, cutoff):
    """Features plus what happened in the 90 days after the cutoff."""
    f = features(tx, cutoff)
    future = tx[(tx.InvoiceDate >= cutoff) & (tx.InvoiceDate < cutoff + DAYS)]
    bought = future[future.Revenue > 0].CustomerID.unique()
    y_buy = pd.Series(f.index.isin(bought).astype(int), index=f.index)
    y_value = future.groupby("CustomerID").Revenue.sum().reindex(f.index).fillna(0)
    return f, y_buy, y_value


def stack(tx, cutoffs):
    parts = [snapshot(tx, c) for c in cutoffs]
    return [pd.concat([p[i] for p in parts]) for i in range(3)]


def models(tx, end):
    """Choose on a validation window, report once on a later test window."""
    test = end.normalize() - DAYS
    valid = test - DAYS
    Xa, ya, va = stack(tx, [valid - k * DAYS for k in (1, 2, 3)])
    Xv, yv, vv = snapshot(tx, valid)
    Xf, yf, vf = stack(tx, [test - k * DAYS for k in (1, 2, 3, 4)])
    Xt, yt, vt = snapshot(tx, test)
    clfs = {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "random_forest": RandomForestClassifier(min_samples_leaf=20, random_state=SEED),
            "gradient_boosting": GradientBoostingClassifier(random_state=SEED)}
    regs = {"linear": LinearRegression(),
            "random_forest": RandomForestRegressor(min_samples_leaf=10, random_state=SEED),
            "gradient_boosting": GradientBoostingRegressor(loss="huber", random_state=SEED)}
    rows = []
    for name, m in clfs.items():
        p = m.fit(Xa, ya).predict_proba(Xv)[:, 1]
        rows.append(("purchase", name, "validation_pr_auc", average_precision_score(yv, p)))
    for name, m in regs.items():
        p = m.fit(Xa, va).predict(Xv)
        rows.append(("value", name, "validation_mae", mean_absolute_error(vv, p)))
    scores = pd.DataFrame(rows, columns=["task", "model", "metric", "score"])
    best_c = scores[scores.task == "purchase"].set_index("model").score.idxmax()
    best_r = scores[scores.task == "value"].set_index("model").score.idxmin()

    clf, reg = clfs[best_c].fit(Xf, yf), regs[best_r].fit(Xf, vf)
    p, v = clf.predict_proba(Xt)[:, 1], reg.predict(Xt)
    top = np.argsort(p)[::-1][:max(1, len(p) // 10)]
    for name, metric, score in [
            (best_c, "test_roc_auc", roc_auc_score(yt, p)),
            (best_c, "test_pr_auc", average_precision_score(yt, p)),
            (best_c, "test_precision_top10pct", yt.iloc[top].mean()),
            (best_c, "test_base_rate", yt.mean())]:
        rows.append(("purchase", name, metric, score))
    for name, pred in [(best_r, v), ("baseline_last_90d", Xt.revenue_90d)]:
        rows += [("value", name, "test_mae", mean_absolute_error(vt, pred)),
                 ("value", name, "test_rmse", mean_squared_error(vt, pred) ** 0.5),
                 ("value", name, "test_r2", r2_score(vt, pred))]
    pd.DataFrame(rows, columns=["task", "model", "metric", "score"]).to_csv(
        OUT / "model_scores.csv", index=False)
    imp = permutation_importance(clf, Xt, yt, n_repeats=5, random_state=SEED,
                                 scoring="average_precision")
    pd.DataFrame({"feature": Xt.columns, "importance": imp.importances_mean}).to_csv(
        OUT / "importance.csv", index=False)

    # Production scores: refit including the newest labelled window.
    X, y, val = [pd.concat(z) for z in ((Xf, Xt), (yf, yt), (vf, vt))]
    clf.fit(X, y)
    reg.fit(X, val)
    joblib.dump({"purchase": clf, "value": reg}, settings.ROOT / "models" / "models.joblib")
    now = features(tx, end)
    now["buy_probability"] = clf.predict_proba(now[X.columns])[:, 1]
    now["predicted_revenue_90d"] = reg.predict(now[X.columns]).clip(0)
    return now


def segment(c):
    Z = StandardScaler().fit_transform(np.log1p(c[["recency", "frequency", "monetary"]].clip(lower=0)))
    checks = []
    for k in range(2, 9):
        km = KMeans(k, n_init=10, random_state=SEED).fit(Z)
        checks.append((k, km.inertia_, silhouette_score(Z, km.labels_), km.labels_))
    pd.DataFrame([x[:3] for x in checks], columns=["k", "inertia", "silhouette"]).to_csv(
        OUT / "cluster_checks.csv", index=False)
    c["cluster"] = max(checks[1:], key=lambda x: x[2])[3]   # best k from 3 to 8
    r = c.recency.rank(pct=True, ascending=False)
    fm = (c.frequency.rank(pct=True) + c.monetary.rank(pct=True)) / 2
    c["segment"] = np.select(
        [(r > .7) & (fm > .7), (r > .4) & (fm > .6), (r > .7) & (c.frequency == 1),
         (r <= .4) & (fm > .6), r <= .25],
        ["Champions", "Loyal", "New", "At Risk", "Inactive"], "Potential Loyalists")
    actions = {"Champions": "Early access; avoid unnecessary discounts",
               "Loyal": "Cross-sell related products", "New": "Second-order follow-up",
               "At Risk": "Test a win-back offer", "Inactive": "Low-cost reactivation email",
               "Potential Loyalists": "Test a repeat-order incentive"}
    c["action"] = c.segment.map(actions)


def hypothesis_tests(tx):
    """Customer-level tests, so each observation is independent."""
    buys = tx[tx.Revenue > 0]
    g = buys.groupby("CustomerID")
    d = pd.DataFrame({"uk": g.Country.first().eq("United Kingdom"), "orders": g.InvoiceNo.nunique()})
    d["aov"] = g.Revenue.sum() / d.orders
    a, b = d[d.uk].aov.to_numpy(), d[~d.uk].aov.to_numpy()
    u = stats.mannwhitneyu(a, b)
    rng = np.random.default_rng(SEED)
    boot = [np.median(rng.choice(b, len(b))) - np.median(rng.choice(a, len(a))) for _ in range(1000)]
    chi = stats.chi2_contingency(pd.crosstab(d.uk, d.orders > 1))
    p1, p0 = (d[~d.uk].orders > 1).mean(), (d[d.uk].orders > 1).mean()
    se = (p1 * (1 - p1) / len(b) + p0 * (1 - p0) / len(a)) ** 0.5
    pd.DataFrame([
        {"H0": "UK and non-UK order values have the same distribution", "H1": "They differ",
         "test": "Mann-Whitney U", "statistic": u.statistic, "p_value": u.pvalue,
         "difference_non_uk_minus_uk": np.median(b) - np.median(a),
         "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5)},
        {"H0": "Repeat buying is independent of UK status", "H1": "They are associated",
         "test": "Chi-square", "statistic": chi.statistic, "p_value": chi.pvalue,
         "difference_non_uk_minus_uk": p1 - p0,
         "ci_low": p1 - p0 - 1.96 * se, "ci_high": p1 - p0 + 1.96 * se},
    ]).to_csv(OUT / "hypothesis_tests.csv", index=False)


def recommend(tx, end):
    """Item similarity against popularity, for products not bought before."""
    buys = tx[tx.Revenue > 0]

    def matrix(d):
        u, users = pd.factorize(d.CustomerID)
        i, items = pd.factorize(d.StockCode)
        M = sparse.csr_matrix((np.ones(len(d)), (u, i)), (len(users), len(items)))
        M.data[:] = 1
        return M, users, items

    def run(history):
        M, users, items = matrix(history)
        N = M @ sparse.diags(1 / np.sqrt(np.asarray(M.sum(0)).ravel()))
        S = (N.T @ N).toarray()
        np.fill_diagonal(S, 0)
        pop = np.asarray(M.sum(0)).ravel()
        for n, user in enumerate(users):
            owned = M[n].indices
            out = {}
            for name, score in [("similarity", S[:, owned].sum(1)), ("popularity", pop.copy())]:
                score[owned] = -np.inf
                out[name] = items[np.argsort(score)[::-1][:10]]
            yield user, set(items[owned]), out

    cut = end - DAYS
    truth = buys[buys.InvoiceDate >= cut].groupby("CustomerID").StockCode.agg(set)
    res, seen = {"similarity": [], "popularity": []}, {"similarity": set(), "popularity": set()}
    for user, owned, out in run(buys[buys.InvoiceDate < cut]):
        new = truth.get(user, set()) - owned
        if new:
            for name, recs in out.items():
                hit = len(new & set(recs))
                res[name].append((hit / 10, hit / len(new), hit > 0))
                seen[name].update(recs)
    catalogue = buys[buys.InvoiceDate < cut].StockCode.nunique()
    pd.DataFrame([{"model": n, "precision@10": np.mean([x[0] for x in v]),
                   "recall@10": np.mean([x[1] for x in v]), "hit_rate@10": np.mean([x[2] for x in v]),
                   "coverage": len(seen[n]) / catalogue} for n, v in res.items() if v]
                 ).to_csv(OUT / "recommender_scores.csv", index=False)
    names = buys.dropna(subset=["Description"]).groupby("StockCode").Description.last()
    pd.DataFrame([(u, c, names.get(c, c)) for u, _, o in run(buys) for c in o["similarity"]],
                 columns=["CustomerID", "StockCode", "Description"]).to_parquet(
        OUT / "recommendations.parquet", index=False)
    # Pairwise association rules among the 300 most frequent products.
    top = buys.groupby("StockCode").InvoiceNo.nunique().nlargest(300).index
    M, inv, items = matrix(buys[buys.StockCode.isin(top)].rename(
        columns={"CustomerID": "_", "InvoiceNo": "CustomerID"}))
    total = buys.InvoiceNo.nunique()
    C = (M.T @ M).toarray()
    n = C.diagonal().copy()
    rules = [(names.get(items[i]), names.get(items[j]), C[i, j] / total, C[i, j] / n[i],
              C[i, j] * total / (n[i] * n[j]))
             for i, j in zip(*np.nonzero(C >= .01 * total)) if i != j]
    pd.DataFrame(rules, columns=["if_bought", "also_buys", "support", "confidence", "lift"]
                 ).astype({"lift": float}).nlargest(100, "lift").to_csv(OUT / "rules.csv", index=False)


def forecast(tx, end):
    """Weekly demand for the top 30 products, rolling-origin backtest."""
    buys = tx[tx.Revenue > 0]
    top = buys.groupby("StockCode").Quantity.sum().nlargest(30).index
    weekly = (buys[buys.StockCode.isin(top)].set_index("InvoiceDate").groupby("StockCode")
              .resample("W-SUN").Quantity.sum().unstack(0, fill_value=0))
    weekly = weekly.reindex(pd.date_range(weekly.index.min(), weekly.index.max(),
                                          freq="W-SUN"), fill_value=0)
    weekly = weekly[weekly.index <= end.normalize()]   # drop the partial week

    def ses(y):
        level = y[0]
        for value in y[1:]:
            level = .3 * value + .7 * level
        return np.repeat(level, 4)

    methods = {"naive": lambda y: np.repeat(y[-1], 4),
               "moving_average": lambda y: np.repeat(y[-4:].mean(), 4),
               "exp_smoothing": ses,
               "seasonal_naive": lambda y: y[-52:-48]}
    out = []
    for code in weekly:
        y = weekly[code].to_numpy(float)
        err = {m: [y[o:o + 4] - f(y[:o]) for o in range(len(y) - 16, len(y) - 4, 4)]
               for m, f in methods.items()}
        best = min(err, key=lambda m: np.abs(err[m]).sum())
        final = methods[best](y[:-4])                   # untouched last 4 weeks
        nxt = methods[best](y)
        spread = 1.28 * np.sqrt(np.mean(np.square(err[best])))
        for h in range(4):
            out.append((code, weekly.index[-1] + pd.Timedelta(weeks=h + 1), best, nxt[h],
                        max(0, nxt[h] - spread), nxt[h] + spread,
                        np.abs(y[-4:] - final).sum() / max(y[-4:].sum(), 1)))
    pd.DataFrame(out, columns=["StockCode", "week", "method", "forecast", "low", "high",
                               "test_wape"]).to_csv(OUT / "forecasts.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (settings.ROOT / "models").mkdir(exist_ok=True)
    folder = settings.ROOT / "data" / "processed"
    tx = pd.concat([pd.read_parquet(folder / f"{n}.parquet") for n in ("sales", "returns")])
    end = tx.InvoiceDate.max()
    known = tx.dropna(subset=["CustomerID"])

    tx.groupby(tx.InvoiceDate.dt.to_period("M").astype(str)).Revenue.sum().rename_axis(
        "month").to_csv(OUT / "monthly.csv")
    tx.groupby("Country").Revenue.sum().nlargest(10).to_csv(OUT / "countries.csv")
    print("Statistics..."); hypothesis_tests(known)
    print("Models..."); customers = models(known, end)
    print("Segments..."); segment(customers)
    customers.reset_index().to_parquet(OUT / "customers.parquet", index=False)
    print("Recommendations..."); recommend(known, end)
    print("Forecasts..."); forecast(tx, end)
    print("Done. Results are in reports/app")


if __name__ == "__main__":
    main()
