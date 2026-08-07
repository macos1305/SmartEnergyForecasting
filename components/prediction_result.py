import streamlit as st
import pandas as pd
import plotly.graph_objects as go


def prediction_result(predictions):

    st.subheader("Prediction Results")

    pred_df = pd.DataFrame({
        "Prediction": predictions
    })

    # -----------------------------
    # Statistics
    # -----------------------------

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Average Prediction",
            f"{pred_df['Prediction'].mean():.4f} kW"
        )

    with c2:
        st.metric(
            "Maximum Prediction",
            f"{pred_df['Prediction'].max():.4f} kW"
        )

    with c3:
        st.metric(
            "Minimum Prediction",
            f"{pred_df['Prediction'].min():.4f} kW"
        )

    st.divider()

    # -----------------------------
    # Prediction Chart
    # -----------------------------

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=pred_df.index,
            y=pred_df["Prediction"],
            mode="lines",
            name="Prediction"
        )
    )

    fig.update_layout(

        title="Predicted Energy Consumption",

        xaxis_title="Samples",

        yaxis_title="Energy (kW)",

        template="plotly_white",

        height=500
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # -----------------------------
    # Prediction Table
    # -----------------------------

    st.subheader("Prediction Table")

    st.dataframe(
        pred_df.head(100),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # -----------------------------
    # Download
    # -----------------------------

    csv = pred_df.to_csv(index=False)

    st.download_button(
        label="Download Predictions",
        data=csv,
        file_name="predictions.csv",
        mime="text/csv"
    )