import streamlit as st


def about_page():

    st.title("🚀 Smart Energy Forecasting Platform")

    st.markdown("""
AI-powered household energy forecasting system that combines multiple machine
learning and deep learning models to predict electricity consumption,
detect concept drift, and explain predictions using SHAP.
""")

    st.divider()

    # --------------------------------------------------
    # Project Overview
    # --------------------------------------------------

    st.header("📖 Project Overview")

    st.write("""
This project predicts household energy consumption using an ensemble of
multiple forecasting models.

The system automatically:

- Predicts future energy consumption
- Detects concept drift using ADWIN
- Explains predictions using SHAP
- Visualizes analytics
- Provides downloadable reports
""")

    st.divider()

    # --------------------------------------------------
    # AI Models
    # --------------------------------------------------

    st.header("🤖 AI Models")

    c1, c2 = st.columns(2)

    with c1:

        st.success("ARIMA-RF Hybrid")

        st.success("CNN-BiLSTM")

    with c2:

        st.success("AutoGluon")

        st.success("PSO Meta Learner")

    st.divider()

    # --------------------------------------------------
    # Features
    # --------------------------------------------------

    st.header("⚡ Platform Features")

    st.markdown("""
- Energy Consumption Prediction
- Real-time Drift Detection
- SHAP Explainability
- Interactive Dashboard
- Prediction Analytics
- Downloadable Reports
""")

    st.divider()

    # --------------------------------------------------
    # Workflow
    # --------------------------------------------------

    st.header("📁 System Workflow")

    st.code("""
Upload Dataset
        ↓
Prediction
        ↓
PSO Ensemble
        ↓
Drift Detection
        ↓
SHAP Explainability
        ↓
Analytics Dashboard
        ↓
Download Reports
""")

    st.divider()

    # --------------------------------------------------
    # Technology Stack
    # --------------------------------------------------

    st.header("🛠 Technology Stack")

    left, right = st.columns(2)

    with left:

        st.markdown("""
### Machine Learning

- Random Forest
- AutoGluon
- ARIMA
- CNN
- BiLSTM
- PSO
""")

    with right:

        st.markdown("""
### Software

- Python
- Streamlit
- Plotly
- Pandas
- NumPy
- SHAP
- River (ADWIN)
""")

    st.divider()

    # --------------------------------------------------
    # Performance Metrics
    # --------------------------------------------------

    st.header("📊 Evaluation Metrics")

    st.markdown("""
The project evaluates model performance using:

- RMSE
- MAE
- MAPE
- R² Score
""")

    st.divider()

    # --------------------------------------------------
    # Footer
    # --------------------------------------------------

    st.caption(
        "Smart Energy Forecasting Platform | AI-Powered Household Energy Analytics"
    )