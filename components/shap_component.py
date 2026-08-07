import streamlit as st
import pandas as pd
import shap
import matplotlib.pyplot as plt


def shap_dashboard(explainer, X):

    st.subheader("SHAP Explainability")

    with st.spinner("Calculating SHAP values..."):

        shap_values = explainer(X)

    st.success("SHAP values calculated successfully.")

    st.divider()

    st.subheader("Feature Importance")

    fig, ax = plt.subplots(figsize=(10, 6))

    shap.plots.bar(
        shap_values,
        show=False
    )

    st.pyplot(fig)

    st.divider()

    st.subheader("SHAP Summary Plot")

    fig, ax = plt.subplots(figsize=(10, 6))

    shap.summary_plot(
        shap_values.values,
        X,
        show=False
    )

    st.pyplot(fig)

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        X.head(),
        use_container_width=True,
        hide_index=True
    )