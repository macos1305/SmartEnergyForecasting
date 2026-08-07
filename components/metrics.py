import streamlit as st


def metric_cards(rmse, mae, r2, mape):

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            label="RMSE",
            value=f"{rmse:.4f}",
            help="Lower values indicate better model performance."
        )

    with c2:
        st.metric(
            label="MAE",
            value=f"{mae:.4f}",
            help="Average prediction error."
        )

    with c3:
        st.metric(
            label="R² Score",
            value=f"{r2:.4f}",
            help="Closer to 1 indicates a better fit."
        )

    with c4:
        st.metric(
            label="MAPE",
            value=f"{mape:.2f}%"
        )