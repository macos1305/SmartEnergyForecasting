import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


def analytics_dashboard(pred):

    # ------------------------------------------
    # Detect Prediction Column
    # ------------------------------------------

    if "Prediction" in pred.columns:
        prediction_col = "Prediction"

    elif "Predicted" in pred.columns:
        prediction_col = "Predicted"

    else:
        st.error("Prediction column not found.")
        return

    # ------------------------------------------
    # Error Calculation
    # ------------------------------------------

    if "Actual" in pred.columns:

        pred = pred.copy()

        pred["Error"] = pred["Actual"] - pred[prediction_col]
        pred["Absolute Error"] = pred["Error"].abs()

    # ==========================================
    # Prediction Distribution
    # ==========================================

    c1, c2 = st.columns(2)

    with c1:

        fig = px.histogram(
            pred,
            x=prediction_col,
            nbins=40,
            title="Prediction Distribution",
            color_discrete_sequence=["#3B82F6"]
        )

        fig.update_layout(
            template="plotly_dark",
            height=420
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with c2:

        fig = px.box(
            pred,
            y=prediction_col,
            title="Prediction Spread",
            color_discrete_sequence=["#10B981"]
        )

        fig.update_layout(
            template="plotly_dark",
            height=420
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # ==========================================
    # Actual vs Prediction
    # ==========================================

    if "Actual" in pred.columns:

        c1, c2 = st.columns(2)

        with c1:

            fig = px.scatter(
                pred.iloc[:1000],
                x="Actual",
                y=prediction_col,
                title="Actual vs Prediction",
                opacity=0.7
            )

            fig.update_layout(
                template="plotly_dark",
                height=420
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with c2:

            fig = px.histogram(
                pred,
                x="Error",
                nbins=40,
                title="Prediction Error Distribution",
                color_discrete_sequence=["#EF4444"]
            )

            fig.update_layout(
                template="plotly_dark",
                height=420
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.divider()

    # ==========================================
    # Rolling Average
    # ==========================================

    rolling = pred[prediction_col].rolling(24, min_periods=1).mean()

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=pred.index,
            y=rolling,
            mode="lines",
            name="24 Sample Rolling Average"
        )
    )

    fig.update_layout(
        title="Prediction Trend",
        template="plotly_dark",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ==========================================
    # Correlation Heatmap
    # ==========================================

    if "Actual" in pred.columns:

        st.divider()

        corr = pred[
            ["Actual", prediction_col, "Error", "Absolute Error"]
        ].corr()

        fig = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="Blues",
            title="Correlation Matrix"
        )

        fig.update_layout(
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )