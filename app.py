import json
import pickle

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="💳", layout="wide")
BLUE, RED, GREEN = "#1F4E9C", "#C8323C", "#1B7F5C"
st.markdown("""<style>
.block-container {padding-top: 3.5rem; max-width: 1200px;}
.banner {background:#14213D; color:#fff; padding:1.4rem 1.8rem; border-radius:10px; margin-bottom:1rem;}
.banner h1 {color:#fff; font-size:2rem; margin:0; padding:0;}
.banner p {margin:.3rem 0 0; color:#C9D6EE;}
[data-testid="stMetric"] {background:#fff; border:1px solid #D8E0EE; border-radius:8px; padding:.8rem 1rem;}
</style>
<div class="banner"><h1>Credit Card Fraud Detection</h1>
<p>Neural network screening for card transactions</p></div>""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    with open("preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    with open("config.json") as f:
        config = json.load(f)
    with open("dashboard.json") as f:
        stats = json.load(f)
    test = np.load("eval.npz")
    model = tf.keras.models.load_model("model.keras")
    return preprocessor, model, config, stats, test["y"], test["p"]


try:
    preprocessor, model, config, stats, y_test, p_test = load_artifacts()
    samples = pd.read_csv("sample_transactions.csv")
except Exception as e:
    st.error(f"A project file could not be loaded. Keep all files next to app.py.\n\n{e}")
    st.stop()

features = config["features"]
with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Decision threshold", 0.0, 1.0, float(config["threshold"]), 0.001, format="%.3f")
    st.caption("A transaction is flagged when its fraud score reaches this value. "
               "Lower values catch more fraud but raise more false alarms.")


def predict(data):
    return model.predict(preprocessor.transform(data[features]), verbose=0).ravel()


def bars(data, x, y, title, color=BLUE, sort=None):
    chart = alt.Chart(data, title=title, height=280).mark_bar(color=color).encode(
        x=alt.X(f"{x}:N", sort=sort, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:Q", title=None), tooltip=list(data.columns))
    st.altair_chart(chart, use_container_width=True)


overview, performance, check, batch = st.tabs(
    ["Dashboard", "Model performance", "Check a transaction", "Check a file"])

with overview:
    a, b, c = st.columns(3)
    a.metric("Transactions", f"{stats['total']:,}")
    b.metric("Frauds", f"{stats['fraud']:,}")
    c.metric("Fraud rate", f"{stats['fraud'] / stats['total']:.3%}")
    hour, amount = pd.DataFrame(stats["hour"]), pd.DataFrame(stats["amount"])
    for table in (hour, amount):
        table["rate"] = table["fraud"] / table["total"] * 100
    left, right = st.columns(2)
    with left:
        bars(hour, "key", "total", "Transactions by hour", sort=None)
        bars(amount, "key", "rate", "Fraud rate (%) by amount", RED, list(amount["key"]))
    with right:
        bars(hour, "key", "rate", "Fraud rate (%) by hour", RED, list(hour["key"]))
        corr = pd.DataFrame(stats["corr"])
        bars(corr, "feature", "value", "Features most correlated with fraud", sort=list(corr["feature"]))
    st.caption("Based on creditcard.csv after removing duplicates. Hour counts from the first transaction.")

with performance:
    flagged = p_test >= threshold
    tp = int((flagged & (y_test == 1)).sum())
    fp = int((flagged & (y_test == 0)).sum())
    fn = int((~flagged & (y_test == 1)).sum())
    tn = int((~flagged & (y_test == 0)).sum())
    a, b, c, d = st.columns(4)
    a.metric("Frauds caught", f"{tp} of {tp + fn}")
    b.metric("False alarms", f"{fp:,}")
    c.metric("Recall", f"{tp / max(tp + fn, 1):.1%}")
    d.metric("Precision", f"{tp / max(tp + fp, 1):.1%}")
    left, right = st.columns(2)
    with left:
        cm = pd.DataFrame({"Actual": ["Genuine", "Genuine", "Fraud", "Fraud"],
                           "Predicted": ["Genuine", "Fraud"] * 2, "Count": [tn, fp, fn, tp]})
        base = alt.Chart(cm, title="Confusion matrix", height=300).encode(
            x=alt.X("Predicted:N", sort=["Genuine", "Fraud"], axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Actual:N", sort=["Genuine", "Fraud"]))
        cells = base.mark_rect().encode(color=alt.Color("Count:Q", scale=alt.Scale(type="symlog"), legend=None))
        text = base.mark_text(size=18, fontWeight="bold").encode(
            text=alt.Text("Count:Q", format=","),
            color=alt.condition("datum.Count > 1000", alt.value("white"), alt.value("#14213D")))
        st.altair_chart(cells + text, use_container_width=True)
    with right:
        rows = []
        for t in np.linspace(0.01, 0.99, 99):
            f = p_test >= t
            hit = (f & (y_test == 1)).sum()
            rows.append((t, "Recall", hit / (y_test == 1).sum()))
            rows.append((t, "Precision", hit / max(f.sum(), 1)))
        curve = pd.DataFrame(rows, columns=["Threshold", "Measure", "Score"])
        lines = alt.Chart(curve, title="Effect of the threshold", height=300).mark_line().encode(
            x="Threshold:Q", y="Score:Q",
            color=alt.Color("Measure:N", scale=alt.Scale(range=[BLUE, RED]), legend=alt.Legend(orient="bottom")))
        rule = alt.Chart(pd.DataFrame({"Threshold": [threshold]})).mark_rule(strokeDash=[4, 4]).encode(x="Threshold:Q")
        st.altair_chart(lines + rule, use_container_width=True)
    st.caption(f"Measured on {len(y_test):,} test transactions the model did not train on.")

with check:
    choice = st.radio("Start from", ["Typical values", "A real fraud example", "A real genuine example"],
                      horizontal=True)
    if choice == "Typical values":
        start = config["medians"]
    else:
        start = samples.iloc[0 if "fraud" in choice else 10].to_dict()
    left, right = st.columns(2)
    with left:
        values = dict(start)
        values["Amount"] = st.number_input("Amount", min_value=0.0, value=float(start["Amount"]), key=f"a{choice}")
        values["Hour"] = st.slider("Hour", 0, 23, int(start["Hour"]), key=f"h{choice}")
        with st.expander("Anonymised values V1 to V28"):
            columns = st.columns(4)
            for i in range(28):
                name = f"V{i + 1}"
                values[name] = columns[i % 4].number_input(
                    name, value=float(start[name]), format="%.4f", key=f"{name}{choice}")
    with right:
        score = float(predict(pd.DataFrame([values]))[0])
        risky = score >= threshold
        ring = pd.DataFrame({"part": ["score", "rest"], "value": [score, 1 - score]})
        donut = alt.Chart(ring, height=260).mark_arc(innerRadius=80).encode(
            theta="value:Q", order=alt.Order("part:N", sort="descending"),
            color=alt.Color("part:N", legend=None,
                            scale=alt.Scale(domain=["score", "rest"], range=[RED if risky else GREEN, "#D8E0EE"])))
        st.altair_chart(donut, use_container_width=True)
        st.metric("Fraud score", f"{score:.1%}")
        if risky:
            st.error("Flagged as possible fraud. Review this transaction.")
        else:
            st.success("Not flagged.")

with batch:
    file = st.file_uploader("CSV with V1 to V28, Amount, and Time or Hour", type="csv")
    st.download_button("Download a sample file", samples.to_csv(index=False), "sample_transactions.csv", "text/csv")
    if file:
        data = pd.read_csv(file)
        if "Hour" not in data and "Time" in data:
            data["Hour"] = (data["Time"] // 3600 % 24).astype(int)
        missing = [c for c in features if c not in data]
        if missing or data[features].isnull().any().any():
            st.error(f"Missing columns: {', '.join(missing)}" if missing else "The file has empty feature values.")
        else:
            data["Fraud score"] = predict(data)
            data["Result"] = np.where(data["Fraud score"] >= threshold, "Flagged", "Not flagged")
            count = int((data["Result"] == "Flagged").sum())
            a, b, c = st.columns(3)
            a.metric("Transactions", f"{len(data):,}")
            b.metric("Flagged", f"{count:,}")
            c.metric("Flagged amount", f"{data.loc[data['Result'] == 'Flagged', 'Amount'].sum():,.2f}")
            summary = data["Result"].value_counts().rename_axis("Result").reset_index(name="Count")
            bars(summary, "Result", "Count", "Results")
            st.dataframe(data.sort_values("Fraud score", ascending=False)
                         [["Fraud score", "Result", "Amount", "Hour"]].head(1000), use_container_width=True)
            st.download_button("Download results", data.to_csv(index=False), "predictions.csv", "text/csv")
