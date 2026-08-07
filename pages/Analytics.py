import streamlit as st
import pandas as pd

from components.sidebar import sidebar
from components.header import header
from components.analytics import analytics_dashboard

# =====================================================
# Page Configuration
# =====================================================

st.set_page_config(
    page_title="Analytics",
    page_icon="📊",
    layout="wide"
)

# =====================================================
# Sidebar & Header
# =====================================================

sidebar()
header()

st.subheader("Prediction Analytics")

st.write(
    "Detailed analysis of the Smart Energy Forecasting model predictions."
)

# =====================================================
# Prediction Time
# =====================================================

if "prediction_time" in st.session_state:

    st.caption(
        f"Last Prediction : {st.session_state['prediction_time']}"
    )

st.divider()

# =====================================================
# Load Predictions
# =====================================================

if "predictions" in st.session_state:

    pred = st.session_state["predictions"]

    st.success("Using latest prediction results.")

else:

    try:

        pred = pd.read_csv(
            "results/pso_predictions.csv"
        )

        st.info(
            "Loaded saved prediction results."
        )

    except Exception:

        st.error(
            "Prediction results not found.\n\nPlease run predictions first."
        )

        st.stop()

# =====================================================
# Detect Prediction Column
# =====================================================

if "Prediction" in pred.columns:

    prediction_col = "Prediction"

elif "Predicted" in pred.columns:

    prediction_col = "Predicted"

else:

    st.error(
        "Prediction column not found."
    )

    st.stop()

# =====================================================
# Summary
# =====================================================

st.subheader("Prediction Summary")

c1, c2, c3, c4 = st.columns(4)

with c1:

    st.metric(
        "Total Predictions",
        f"{len(pred):,}"
    )

with c2:

    st.metric(
        "Average",
        f"{pred[prediction_col].mean():.4f}"
    )

with c3:

    st.metric(
        "Maximum",
        f"{pred[prediction_col].max():.4f}"
    )

with c4:

    st.metric(
        "Minimum",
        f"{pred[prediction_col].min():.4f}"
    )

st.divider()

# =====================================================
# Additional Statistics
# =====================================================

st.subheader("Statistics")

left, right = st.columns(2)

with left:

    st.metric(
        "Standard Deviation",
        f"{pred[prediction_col].std():.4f}"
    )

with right:

    st.metric(
        "Median",
        f"{pred[prediction_col].median():.4f}"
    )

st.divider()

# =====================================================
# Analytics Charts
# =====================================================

analytics_dashboard(pred)

st.divider()

# =====================================================
# Raw Prediction Data
# =====================================================

st.subheader("Prediction Results")

st.dataframe(
    pred,
    use_container_width=True,
    hide_index=True
)

st.divider()

# =====================================================
# Download
# =====================================================

st.download_button(
    label="Download Prediction Results",
    data=pred.to_csv(index=False),
    file_name="prediction_results.csv",
    mime="text/csv",
    use_container_width=True
)