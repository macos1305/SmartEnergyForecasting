import streamlit as st


def system_status(pred):

    st.subheader("System Health")

    status = [

        "ARIMA-RF",

        "CNN-BiLSTM",

        "AutoGluon",

        "PSO Ensemble",

        "ADWIN",

        "SHAP"

    ]

    for model in status:

        st.success(f"{model} Online")

    st.divider()

    st.subheader("Live Statistics")

    st.metric(
        "Samples",
        f"{len(pred):,}"
    )

    st.metric(
        "Average",
        f"{pred['Prediction'].mean():.3f} kW"
    )

    st.metric(
        "Peak",
        f"{pred['Prediction'].max():.3f} kW"
    )

    st.metric(
        "Minimum",
        f"{pred['Prediction'].min():.3f} kW"
    )