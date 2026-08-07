import streamlit as st
import pandas as pd
import plotly.express as px

from components.sidebar import sidebar
from components.header import header
from components.metrics import metric_cards
from components.charts import (
    actual_prediction_chart,
    prediction_distribution,
    error_distribution,
)
from components.status import system_status

# -------------------------------------------------------
# Page Configuration
# -------------------------------------------------------

st.set_page_config(
    page_title="Dashboard",
    page_icon="📊",
    layout="wide"
)

# -------------------------------------------------------
# Load CSS
# -------------------------------------------------------

try:

    with open("assets/style.css") as f:

        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

except:

    pass

# -------------------------------------------------------
# Sidebar
# -------------------------------------------------------

sidebar()

# -------------------------------------------------------
# Header
# -------------------------------------------------------

header()

# -------------------------------------------------------
# Load Prediction File
# -------------------------------------------------------

try:

    pred = pd.read_csv(
        "results/pso_predictions.csv"
    )

except Exception as e:

    st.error(
        f"Unable to load predictions.\n\n{e}"
    )

    st.stop()

# -------------------------------------------------------
# Load Metrics File (Optional)
# -------------------------------------------------------

HAS_METRICS = False

try:

    metrics = pd.read_csv(
        "results/pso_metrics.csv"
    )

    rmse = metrics.loc[
        metrics["Metric"] == "RMSE",
        "Value"
    ].iloc[0]

    mae = metrics.loc[
        metrics["Metric"] == "MAE",
        "Value"
    ].iloc[0]

    mape = metrics.loc[
        metrics["Metric"] == "MAPE",
        "Value"
    ].iloc[0]

    r2 = metrics.loc[
        metrics["Metric"] == "R2",
        "Value"
    ].iloc[0]

    HAS_METRICS = True

except:

    HAS_METRICS = False

# -------------------------------------------------------
# Validation
# -------------------------------------------------------

if "Prediction" not in pred.columns:

    st.error(
        "Prediction column missing."
    )

    st.stop()

HAS_ACTUAL = "Actual" in pred.columns

# =======================================================
# KPI Cards
# =======================================================

if HAS_METRICS:

    metric_cards(
        rmse,
        mae,
        r2,
        mape
    )

else:

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "Predictions",
            len(pred)
        )

    with c2:

        st.metric(
            "Average Prediction",
            f"{pred['Prediction'].mean():.4f}"
        )

    with c3:

        st.metric(
            "Maximum Prediction",
            f"{pred['Prediction'].max():.4f}"
        )

st.divider()

# =======================================================
# Main Chart
# =======================================================

if HAS_ACTUAL:

    st.subheader(
        "Actual vs Predicted Energy Consumption"
    )

    st.plotly_chart(

        actual_prediction_chart(
            pred.iloc[:500]
        ),

        use_container_width=True

    )

else:

    st.subheader(
        "Prediction Trend"
    )

    fig = px.line(

        pred.head(1000),

        y="Prediction",

        title="Prediction Trend"

    )

    fig.update_layout(

        template="plotly_dark",

        height=500,

        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20
        )

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

st.divider()
# =======================================================
# Distribution Charts
# =======================================================

left, right = st.columns(2)

with left:

    st.subheader("Prediction Distribution")

    st.plotly_chart(

        prediction_distribution(pred),

        use_container_width=True

    )

with right:

    if HAS_ACTUAL:

        st.subheader("Prediction Error Distribution")

        st.plotly_chart(

            error_distribution(pred),

            use_container_width=True

        )

    else:

        st.subheader("Prediction Statistics")

        stats = pd.DataFrame({

            "Statistic": [

                "Average",

                "Median",

                "Minimum",

                "Maximum",

                "Standard Deviation"

            ],

            "Value": [

                pred["Prediction"].mean(),

                pred["Prediction"].median(),

                pred["Prediction"].min(),

                pred["Prediction"].max(),

                pred["Prediction"].std()

            ]

        })

        st.dataframe(

            stats,

            hide_index=True,

            use_container_width=True

        )

st.divider()

# =======================================================
# Bottom Section
# =======================================================

left, right = st.columns([2, 1])

with left:

    st.subheader("Recent Predictions")

    st.dataframe(

        pred.tail(20),

        use_container_width=True,

        hide_index=True

    )

with right:

    system_status(pred)

st.divider()

# =======================================================
# Prediction Insights
# =======================================================

st.subheader("Prediction Insights")

c1, c2, c3 = st.columns(3)

with c1:

    st.info(f"""
**Average Prediction**

{pred["Prediction"].mean():.4f} kW
""")

with c2:

    st.success(f"""
**Peak Prediction**

{pred["Prediction"].max():.4f} kW
""")

with c3:

    st.warning(f"""
**Minimum Prediction**

{pred["Prediction"].min():.4f} kW
""")

st.divider()

# =======================================================
# Download Section
# =======================================================

st.subheader("Download Results")

col1, col2 = st.columns(2)

with col1:

    st.download_button(

        label="📥 Download Predictions",

        data=pred.to_csv(index=False),

        file_name="pso_predictions.csv",

        mime="text/csv",

        use_container_width=True

    )

with col2:

    try:

        drift = pd.read_csv(
            "results/drift_results.csv"
        )

        st.download_button(

            label="📥 Download Drift Report",

            data=drift.to_csv(index=False),

            file_name="drift_results.csv",

            mime="text/csv",

            use_container_width=True

        )

    except:

        st.button(

            "Drift Report Not Available",

            disabled=True,

            use_container_width=True

        )

st.divider()

# =======================================================
# Footer
# =======================================================

st.caption(
    "⚡ Smart Energy Forecasting Platform | Dashboard"
)