import streamlit as st
import pandas as pd
import numpy as np
import time

from utils.inference import SmartEnergyInference
from components.sidebar import sidebar
from components.header import header

# -----------------------------------------------------
# Page Configuration
# -----------------------------------------------------

st.set_page_config(
    page_title="Predictions",
    page_icon="⚡",
    layout="wide"
)

# -----------------------------------------------------
# Load CSS
# -----------------------------------------------------

try:
    with open("assets/style.css") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )
except FileNotFoundError:
    pass

# -----------------------------------------------------
# Sidebar
# -----------------------------------------------------

sidebar()

# -----------------------------------------------------
# Header
# -----------------------------------------------------

header()

# -----------------------------------------------------
# Title
# -----------------------------------------------------

st.subheader("Energy Consumption Prediction")

st.info(
    """
Upload a **preprocessed dataset** generated from your preprocessing pipeline.

The dataset must contain all engineered features used during model training,
including lag features, rolling statistics, cyclical features and interaction
features.
"""
)

st.divider()

# -----------------------------------------------------
# Upload CSV
# -----------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Preprocessed CSV Dataset",
    type=["csv"]
)

# -----------------------------------------------------
# Stop if no file uploaded
# -----------------------------------------------------

if uploaded_file is None:

    st.info(
        "Upload a CSV dataset to begin prediction."
    )

    st.stop()

# -----------------------------------------------------
# Read CSV
# -----------------------------------------------------

try:

    df = pd.read_csv(uploaded_file)

except Exception as e:

    st.error(
        f"Unable to read uploaded CSV.\n\n{e}"
    )

    st.stop()

st.success("Dataset uploaded successfully.")

# -----------------------------------------------------
# Dataset Information
# -----------------------------------------------------

st.subheader("Dataset Information")

c1, c2, c3 = st.columns(3)

with c1:

    st.metric(
        "Rows",
        len(df)
    )

with c2:

    st.metric(
        "Columns",
        len(df.columns)
    )

with c3:

    st.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

st.divider()

# -----------------------------------------------------
# Dataset Preview
# -----------------------------------------------------

st.subheader("Dataset Preview")

st.dataframe(
    df.head(10),
    use_container_width=True,
    hide_index=True
)

# -----------------------------------------------------
# Column Viewer
# -----------------------------------------------------

with st.expander("View Dataset Columns"):

    st.write(df.columns.tolist())

st.divider()

# -----------------------------------------------------
# Prediction Button
# -----------------------------------------------------

run_prediction = st.button(
    "Run Prediction",
    use_container_width=True
)

if not run_prediction:

    st.stop()
# -----------------------------------------------------
# Progress Bar
# -----------------------------------------------------

progress = st.progress(0)

status = st.empty()

# -----------------------------------------------------
# Load Models
# -----------------------------------------------------

status.info("Loading AI Models...")

progress.progress(15)

time.sleep(0.3)

try:

    engine = SmartEnergyInference()

except Exception as e:

    st.error(
        f"Unable to load AI models.\n\n{e}"
    )

    st.stop()

# -----------------------------------------------------
# Run Inference
# -----------------------------------------------------

status.info("Running AI Prediction...")

progress.progress(40)

try:

    prediction = engine.predict(df)

except Exception as e:

    st.exception(e)

    st.stop()

prediction = np.asarray(
    prediction
).flatten()

# -----------------------------------------------------
# Prediction DataFrame
# -----------------------------------------------------

pred_df = pd.DataFrame({

    "Prediction": prediction

})

progress.progress(60)

status.info("Prediction completed.")

# -----------------------------------------------------
# Save Prediction Results
# -----------------------------------------------------

pred_df.to_csv(

    "results/pso_predictions.csv",

    index=False

)

st.session_state["predictions"] = pred_df

st.session_state["prediction_time"] = pd.Timestamp.now()

status.success("Prediction results saved.")

progress.progress(70)

# -----------------------------------------------------
# Drift Detection
# -----------------------------------------------------

status.info("Running Drift Detection...")

progress.progress(80)

from utils.drift_detector import DriftDetector

detector = DriftDetector()

drift_records = []

for i, value in enumerate(pred_df["Prediction"]):

    drift_records.append({

        "Index": i + 1,

        "Prediction": float(value),

        "Drift": detector.update(float(value))

    })

drift_df = pd.DataFrame(drift_records)

drift_df.to_csv(

    "results/drift_results.csv",

    index=False

)

st.session_state["drift_results"] = drift_df

# -----------------------------------------------------
# SHAP Explainability
# -----------------------------------------------------

status.info("Generating SHAP Explainability...")

progress.progress(90)

from utils.explainability import Explainability

try:

    # ---------------------------------------------
    # Reuse already-loaded Random Forest model
    # ---------------------------------------------

    rf_model = engine.models["rf"]

    feature_scaler = engine.models["feature_scaler"]

    explainer = Explainability(rf_model)

    # ---------------------------------------------
    # Prepare feature matrix
    # ---------------------------------------------

    X = df.copy()

    if "use [kW]" in X.columns:

        X.drop(columns=["use [kW]"], inplace=True)

    if "time" in X.columns:

        X.drop(columns=["time"], inplace=True)

    if "Living room[kW]" in X.columns:

        X.rename(

            columns={

                "Living room[kW]": "Living room [kW]"

            },

            inplace=True

        )

    expected = feature_scaler.feature_names_in_

    X = X[expected]

    # ---------------------------------------------
    # Explain only first 200 samples
    # ---------------------------------------------

    MAX_SHAP_SAMPLES = 20

    X = X.head(MAX_SHAP_SAMPLES)

    start = time.time()

    shap_values, shap_data = explainer.explain(X)

    end = time.time()

    np.save(

        "results/shap_values.npy",

        shap_values

    )

    shap_data.to_csv(

        "results/shap_data.csv",

        index=False

    )

    st.session_state["shap_values"] = shap_values

    st.session_state["shap_data"] = shap_data

    st.success(

        f"✅ SHAP generated successfully in {end-start:.2f} seconds"

    )

except Exception as e:

    st.exception(e)

progress.progress(100)

status.success("All processing completed successfully!")
# -----------------------------------------------------
# Prediction Summary
# -----------------------------------------------------

st.divider()

st.subheader("Prediction Summary")

c1, c2, c3, c4 = st.columns(4)

with c1:

    st.metric(
        "Predictions",
        len(pred_df)
    )

with c2:

    st.metric(
        "Average",
        f"{pred_df['Prediction'].mean():.4f}"
    )

with c3:

    st.metric(
        "Maximum",
        f"{pred_df['Prediction'].max():.4f}"
    )

with c4:

    st.metric(
        "Minimum",
        f"{pred_df['Prediction'].min():.4f}"
    )

st.divider()

# -----------------------------------------------------
# Prediction Results
# -----------------------------------------------------

st.subheader("Prediction Results")

st.dataframe(

    pred_df.head(20),

    hide_index=True,

    use_container_width=True

)

# -----------------------------------------------------
# Prediction Trend
# -----------------------------------------------------

st.subheader("Prediction Trend")

st.line_chart(

    pred_df["Prediction"],

    use_container_width=True

)

st.divider()

# -----------------------------------------------------
# Prediction Statistics
# -----------------------------------------------------

left, right = st.columns(2)

with left:

    st.subheader("Prediction Statistics")

    stats = pd.DataFrame({

        "Statistic": [

            "Mean",

            "Median",

            "Standard Deviation",

            "Minimum",

            "Maximum"

        ],

        "Value": [

            pred_df["Prediction"].mean(),

            pred_df["Prediction"].median(),

            pred_df["Prediction"].std(),

            pred_df["Prediction"].min(),

            pred_df["Prediction"].max()

        ]

    })

    st.dataframe(

        stats,

        hide_index=True,

        use_container_width=True

    )

with right:

    st.subheader("Prediction Distribution")

    st.bar_chart(

        pred_df["Prediction"].value_counts(
            bins=20,
            sort=False
        ),

        use_container_width=True

    )

st.divider()

# -----------------------------------------------------
# Downloads
# -----------------------------------------------------

st.subheader("Download Results")

col1, col2, col3 = st.columns(3)

with col1:

    st.download_button(

        "📥 Predictions",

        pred_df.to_csv(index=False),

        file_name="pso_predictions.csv",

        mime="text/csv",

        use_container_width=True

    )

with col2:

    st.download_button(

        "📥 Drift Report",

        drift_df.to_csv(index=False),

        file_name="drift_results.csv",

        mime="text/csv",

        use_container_width=True

    )

with col3:

    st.download_button(

        "📥 SHAP Data",

        shap_data.to_csv(index=False),

        file_name="shap_data.csv",

        mime="text/csv",

        use_container_width=True

    )

st.success("Prediction pipeline completed successfully.")
