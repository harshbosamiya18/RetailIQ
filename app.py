"""RetailIQ dashboard. Shows saved results only:  streamlit run app.py"""
import base64
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
OUT = ROOT / "reports" / "app"
COLORS = ["#8b5cf6", "#3b82f6", "#22d3ee", "#34d399", "#fbbf24", "#f472b6"]

st.set_page_config(page_title="RetailIQ", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, .stApp, h1, h2, h3, p, label {font-family:'Inter',sans-serif;}
.stApp {background:radial-gradient(circle at 85% 0%,#1d1b4b 0%,#0a0f24 45%);}
.hero {border-radius:20px;padding:34px 38px;margin-bottom:22px;background-size:cover;
  background-position:center;border:1px solid #2c356b;}
.hero h1 {margin:0;font-size:2.2rem;font-weight:800;color:#fff;}
.hero p {margin:6px 0 0;color:#dbe1ff;}
.card {background:linear-gradient(145deg,#171f45,#111735);border:1px solid #2a3366;
  border-radius:16px;padding:18px 20px;margin-bottom:14px;transition:.2s;}
.card:hover {transform:translateY(-3px);border-color:#8b5cf6;}
.card small {color:#9aa5d1;}
.card b {display:block;font-size:1.7rem;color:#fff;margin-top:4px;}
[data-testid="stSidebar"] {border-right:1px solid #252d5c;}
[data-testid="stSidebar"] [role="radiogroup"] label {width:100%;padding:8px 12px;border-radius:10px;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#1f2857;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:linear-gradient(90deg,#6d28d9,#2563eb);}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {display:none;}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load(name):
    read = pd.read_parquet if name.endswith("parquet") else pd.read_csv
    return read(OUT / name)


def hero(title, subtitle):
    """Banner. Put your own photo at assets/hero.jpg to use it as background."""
    photo = ROOT / "assets" / "hero.jpg"
    back = "linear-gradient(110deg,#4c1d95,#1d4ed8 60%,#0e7490)"
    if photo.exists():
        data = base64.b64encode(photo.read_bytes()).decode()
        back = f"linear-gradient(110deg,#1e1158ee,#0a0f2466),url(data:image/jpeg;base64,{data})"
    st.markdown(f'<div class="hero" style="background-image:{back}"><h1>{title}</h1>'
                f'<p>{subtitle}</p></div>', unsafe_allow_html=True)


def cards(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.markdown(f'<div class="card"><small>{label}</small><b>{value}</b></div>',
                        unsafe_allow_html=True)


def show(fig, title=""):
    fig.update_layout(template="plotly_dark", title=title, colorway=COLORS,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=50, b=10), font_family="Inter")
    st.plotly_chart(fig, theme=None)


def bar(data, x, y, title, horizontal=False):
    fig = px.bar(data, x=x, y=y, orientation="h" if horizontal else "v")
    fig.update_traces(marker_color=COLORS[0])
    if horizontal:
        fig.update_yaxes(categoryorder="total ascending", title="")
    show(fig, title)


if not (OUT / "ab_plan.csv").exists():
    st.error("Run first: python -m src.pipeline  then  python -m src.extras")
    st.stop()

st.sidebar.markdown("## 📊 RetailIQ\nCustomer Intelligence Platform")
page = st.sidebar.radio("Navigate", [
    "🏠 Home", "💷 Sales", "👥 Segments", "🔍 Customer 360", "🛒 Products",
    "📈 Forecasting", "🧪 Statistics", "🤖 Model Lab", "🎯 Action Center", "ℹ️ About"])
st.sidebar.caption("Data: UCI Online Retail II, Dec 2009 to Dec 2011")

c = load("customers.parquet")
recs = load("recommendations.parquet")
names = recs.drop_duplicates("StockCode").set_index("StockCode").Description.to_dict()

if page.endswith("Home"):
    hero("RetailIQ", "Transforming retail data into predictive intelligence and business growth.")
    m, e = load("monthly.csv"), load("eda_summary.csv").iloc[0]
    cards([("Net revenue", f"£{m.Revenue.sum()/1e6:.2f}M"), ("Identified customers", f"{len(c):,}"),
           ("Repeat customer rate", f"{e.repeat_customer_rate:.0%}"),
           ("Average order value", f"£{e.average_order_value:,.0f}")])
    full = m.iloc[:-1]
    fig = px.area(full, x="month", y="Revenue")
    fig.update_traces(line_color=COLORS[0])
    show(fig, "Monthly net revenue (partial December 2011 left out)")
    best = full.loc[full.Revenue.idxmax()]
    champ = c[c.segment == "Champions"]
    cards([("Best month", pd.to_datetime(best.month).strftime("%B %Y")),
           ("Champions: share of customers", f"{len(champ)/len(c):.0%}"),
           ("Champions: share of net spend", f"{champ.monetary.sum()/c.monetary.sum():.0%}")])
    a, b = st.columns(2)
    with a:
        counts = c.segment.value_counts().rename_axis("segment").reset_index(name="customers")
        show(px.pie(counts, names="segment", values="customers", hole=.6, color_discrete_sequence=COLORS), "Customer mix")
    with b:
        bar(load("top_products.csv").head(8), "Revenue", "Description", "Top products", True)

elif page.endswith("Sales"):
    hero("Sales & Revenue", "Where and when the money comes in")
    a, b = st.columns(2)
    with a:
        countries = load("countries.csv")
        fig = px.bar(countries, x="Revenue", y="Country", orientation="h", log_x=True,
                     color_discrete_sequence=COLORS)
        fig.update_yaxes(categoryorder="total ascending", title="")
        show(fig, "Top 10 countries (log scale)")
    with b:
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        week = load("weekday.csv").set_index("day").reindex(days, fill_value=0).reset_index()
        bar(week, "day", "Revenue", "Gross sales by weekday")
    bar(load("top_products.csv"), "Revenue", "Description", "Top 15 products", True)

elif page.endswith("Segments"):
    hero("Customer Segments", "Who to reward, grow and win back")
    s = c.groupby("segment").agg(Customers=("CustomerID", "size"), Recency_days=("recency", "median"),
                                 Orders=("frequency", "median"), Spend_GBP=("monetary", "median"))
    st.dataframe(s.round(0).rename(columns={"Recency_days": "Median days since order",
        "Orders": "Median orders", "Spend_GBP": "Median spend (£)"}))
    show(px.scatter(c, x="recency", y="frequency", color="segment", log_y=True, color_discrete_sequence=COLORS,
                    hover_data=["CustomerID", "monetary"]), "Recency against frequency")
    with st.expander("Clustering checks"):
        st.dataframe(load("cluster_checks.csv"), hide_index=True)
        st.dataframe(load("hierarchical.csv"), hide_index=True)

elif page.endswith("360"):
    hero("Customer 360", "History, predictions and recommendations for one customer")
    group = st.selectbox("Segment", ["All"] + sorted(c.segment.unique()))
    pool = c if group == "All" else c[c.segment == group]
    who = st.selectbox("Customer ID", pool.sort_values("predicted_revenue_90d", ascending=False).CustomerID)
    r = c[c.CustomerID == who].iloc[0]
    cards([("Segment", r.segment), ("Chance of buying in 90 days", f"{r.buy_probability:.0%}"),
           ("Predicted revenue, 90 days", f"£{r.predicted_revenue_90d:,.0f}")])
    cards([("Days since last order", f"{r.recency:.0f}"), ("Orders", f"{r.frequency:.0f}"),
           ("Net spend", f"£{r.monetary:,.0f}"), ("Different products", f"{r['products']:.0f}")])
    st.info(f"Suggested action (not yet tested): {r.action}")
    st.subheader("Recommended products")
    st.dataframe(recs[recs.CustomerID == who][["StockCode", "Description"]], hide_index=True)
    for name, label in [("purchase", "Purchase model"), ("value", "Revenue model")]:
        v = load(f"shap_{name}.parquet")
        v = v[v.CustomerID == who].drop(columns="CustomerID").iloc[0]
        fig = go.Figure(go.Bar(x=v.values, y=v.index, orientation="h",
                               marker_color=["#34d399" if x > 0 else "#f472b6" for x in v]))
        show(fig, f"{label}: what pushed this prediction up or down (not causes)")

elif page.endswith("Products"):
    hero("Product Intelligence", "What sells together")
    rules = load("rules.csv")
    lift = st.slider("Minimum lift", 1.0, float(max(2, rules.lift.max())), 1.0)
    view = rules[rules.lift >= lift].assign(support=lambda d: d.support * 100,
                                            confidence=lambda d: d.confidence * 100)
    st.dataframe(view, hide_index=True, column_config={
        "if_bought": "If a basket has", "also_buys": "It also has",
        "support": st.column_config.NumberColumn("Share of orders", format="%.1f%%"),
        "confidence": st.column_config.NumberColumn("Confidence", format="%.0f%%"),
        "lift": st.column_config.NumberColumn("Lift", format="%.1f")})
    st.subheader("Recommender against popularity baseline")
    st.dataframe(load("recommender_scores.csv"), hide_index=True)

elif page.endswith("Forecasting"):
    hero("Demand Forecasting", "Four weeks ahead for the top 30 products")
    f = load("forecasts.csv")
    f["StockCode"] = f.StockCode.astype(str)
    code = st.selectbox("Product", f.StockCode.unique(), format_func=lambda x: f"{x}: {names.get(x, '')}")
    one = f[f.StockCode == code]
    cards([("Method", one.method.iloc[0].replace("_", " ").title()),
           ("4-week forecast, units", f"{one.forecast.sum():,.0f}"),
           ("Test error (WAPE)", f"{one.test_wape.iloc[0]:.0%}")])
    fig = go.Figure([
        go.Scatter(x=one.week, y=one.high, line_width=0, showlegend=False),
        go.Scatter(x=one.week, y=one.low, line_width=0, fill="tonexty",
                   fillcolor="rgba(139,92,246,.25)", name="Approximate range"),
        go.Scatter(x=one.week, y=one.forecast, name="Forecast", line_color="#22d3ee")])
    show(fig, "Weekly demand (units)")
    if one.test_wape.iloc[0] > 0.5:
        st.warning("Test error is above 50%: treat this product's forecast as unreliable.")
    st.caption("Approximate range. The weeks follow the end of the data in December 2011.")

elif page.endswith("Statistics"):
    hero("Statistical Analysis", "UK against non-UK customers")
    for _, t in load("hypothesis_tests.csv").iterrows():
        with st.container(border=True):
            st.subheader(t.test)
            st.write(f"**H0:** {t.H0}  \n**H1:** {t.H1}")
            cards([("p-value", "< 0.001" if t.p_value < .001 else f"{t.p_value:.3f}"),
                   ("Difference (non-UK minus UK)", f"{t.difference_non_uk_minus_uk:,.2f}"),
                   ("95% interval", f"{t.ci_low:,.2f} to {t.ci_high:,.2f}")])
            st.write("Significant at 5%." if t.p_value < .05 else "Not significant at 5%.")
    st.caption("Association, not causation.")

elif page.endswith("Lab"):
    hero("Model Lab", "Honest evaluation on a later time window")
    m = load("model_scores.csv")
    get = lambda metric: m[m.metric == metric].score.iloc[0]
    cards([("ROC-AUC", f"{get('test_roc_auc'):.2f}"),
           ("Top 10% who bought again", f"{get('test_precision_top10pct'):.0%}"),
           ("All customers who bought again", f"{get('test_base_rate'):.0%}")])
    st.subheader("Revenue model against baseline (test window)")
    v = m[(m.task == "value") & m.metric.str.startswith("test_")]
    st.dataframe(v.pivot(index="model", columns="metric", values="score").round(3))
    st.caption("Lower MAE and RMSE are better; higher R² is better.")
    with st.expander("Model selection on the validation window"):
        st.dataframe(m[m.metric.str.startswith("validation")], hide_index=True)
    for name in ["purchase", "value"]:
        bar(load(f"shap_{name}_global.csv"), "mean_abs_shap", "feature",
            f"Global SHAP: {name} model", True)

elif page.endswith("Center"):
    hero("Action Center", "Turn predictions into a contact list")
    group = st.selectbox("Target segment", sorted(c.segment.unique()))
    size = st.slider("Customers to contact", 10, 500, 100)
    target = c[c.segment == group].nlargest(size, "predicted_revenue_90d")[
        ["CustomerID", "buy_probability", "predicted_revenue_90d", "action"]]
    cards([("Selected", f"{len(target):,}"),
           ("Predicted revenue", f"£{target.predicted_revenue_90d.sum():,.0f}"),
           ("Average buy probability", f"{target.buy_probability.mean():.0%}")])
    st.caption("The revenue model favours typical customers, so totals are likely to understate revenue.")
    st.dataframe(target, hide_index=True, column_config={
        "buy_probability": st.column_config.ProgressColumn("Buy probability", min_value=0, max_value=1),
        "predicted_revenue_90d": st.column_config.NumberColumn("Predicted revenue (£)", format="%.0f"),
        "action": "Suggested action"})
    st.download_button("⬇️ Download list", target.to_csv(index=False), f"{group}_targets.csv")
    st.subheader("Proposed A/B test (not run)")
    st.dataframe(load("ab_plan.csv"), hide_index=True)

else:
    hero("About RetailIQ", "Method, data and limitations")
    st.markdown("""
**Method:** clean and label transactions, build features from past data only,
choose models on one time window and test them on a later one.

**Data:** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), Chen, D.

**Limitations:** one retailer and two years of history; no cost, marketing or
demographic data; revenue is not profit; explanations are not causes; suggested
actions have not been tested.""")
