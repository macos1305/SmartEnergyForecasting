import streamlit as st


def sidebar():

    with st.sidebar:

        st.markdown(
            """
            <h2 style="text-align:center;color:white;">
                Smart Energy
            </h2>
            <p style="text-align:center;color:#94A3B8;">
                AI Forecasting Platform
            </p>
            """,
            unsafe_allow_html=True
        )

        st.divider()

        st.page_link("pages/Dashboard.py", label="Dashboard")
        st.page_link("pages/Predictions.py", label="Predictions")
        st.page_link("pages/Analytics.py", label="Analytics")
        st.page_link("pages/Drift.py", label="Drift Detection")
        st.page_link("pages/SHAP.py", label="SHAP Analysis")
        st.page_link("pages/About.py", label="About")

        st.divider()

        st.subheader("System Health")

        st.success("ARIMA-RF Online")
        st.success("CNN-BiLSTM Online")
        st.success("AutoGluon Online")
        st.success("PSO Online")
        st.success("ADWIN Active")