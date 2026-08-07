import streamlit as st
import pandas as pd

from components.sidebar import sidebar
from components.header import header
from components.drift import drift_dashboard

# -------------------------------------------------------
# Page Configuration
# -------------------------------------------------------

st.set_page_config(
    page_title="Drift Detection",
    page_icon="📉",
    layout="wide"
)

sidebar()
header()

st.subheader("Concept Drift Detection")

st.write(
    "Monitor prediction drift using the ADWIN algorithm."
)

st.divider()

# -------------------------------------------------------
# Load Drift Results
# -------------------------------------------------------

if "drift_results" in st.session_state:

    drift = st.session_state["drift_results"]

    st.success("Using latest drift analysis.")

else:

    try:

        drift = pd.read_csv(
            "results/drift_results.csv"
        )

        st.info("Loaded saved drift results.")

    except Exception:

        st.error(
            "No drift results found.\n\nRun predictions first."
        )

        st.stop()

# -------------------------------------------------------
# Dashboard
# -------------------------------------------------------

drift_dashboard(drift)

st.divider()

st.download_button(
    "Download Drift Report",
    drift.to_csv(index=False),
    file_name="drift_results.csv",
    mime="text/csv",
    use_container_width=True
)