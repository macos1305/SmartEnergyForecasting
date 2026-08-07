import streamlit as st
import pandas as pd
import numpy as np

from components.sidebar import sidebar
from components.header import header
from components.shap import shap_dashboard

# --------------------------------------------------

st.set_page_config(

    page_title="SHAP Explainability",

    page_icon="🧠",

    layout="wide"

)

# --------------------------------------------------

sidebar()

header()

st.subheader("SHAP Explainability")

st.write(
    "Understand how each feature contributes to the model predictions."
)

st.divider()

# --------------------------------------------------
# Load SHAP Results
# --------------------------------------------------

if (

    "shap_values" in st.session_state

    and

    "shap_data" in st.session_state

):

    shap_values = st.session_state["shap_values"]

    shap_data = st.session_state["shap_data"]

    st.success(
        "Using latest SHAP explanation."
    )

else:

    try:

        shap_values = np.load(
            "results/shap_values.npy"
        )

        shap_data = pd.read_csv(
            "results/shap_data.csv"
        )

        st.info(
            "Loaded saved SHAP results."
        )

    except Exception:

        st.error(
            "No SHAP results found.\n\nRun predictions first."
        )

        st.stop()

# --------------------------------------------------

shap_dashboard(
    shap_values,
    shap_data
)

st.divider()

# --------------------------------------------------
# Download
# --------------------------------------------------

st.download_button(

    "Download SHAP Data",

    shap_data.to_csv(index=False),

    file_name="shap_data.csv",

    mime="text/csv",

    use_container_width=True

)