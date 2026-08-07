import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px


def shap_dashboard(shap_values, shap_data):

    # -----------------------------------------
    # Convert SHAP values to DataFrame
    # -----------------------------------------

    shap_df = pd.DataFrame(
        shap_values,
        columns=shap_data.columns
    )

    # -----------------------------------------
    # Calculate Feature Importance
    # -----------------------------------------

    importance = pd.DataFrame({

        "Feature": shap_df.columns,

        "Importance": np.abs(
            shap_df
        ).mean(axis=0)

    })

    importance = importance.sort_values(

        by="Importance",

        ascending=False

    )

    # -----------------------------------------
    # Summary Cards
    # -----------------------------------------

    st.subheader("SHAP Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Features",
        len(shap_df.columns)
    )

    c2.metric(
        "Samples",
        len(shap_df)
    )

    c3.metric(
        "Top Feature",
        importance.iloc[0]["Feature"]
    )

    c4.metric(
        "Average |SHAP|",
        f"{importance['Importance'].mean():.5f}"
    )

    st.divider()

    # -----------------------------------------
    # Feature Importance Chart
    # -----------------------------------------

    st.subheader("Feature Importance")

    fig = px.bar(

        importance.head(15),

        x="Importance",

        y="Feature",

        orientation="h",

        title="Top 15 Important Features"

    )

    fig.update_layout(

        template="plotly_dark",

        height=600,

        yaxis=dict(
            categoryorder="total ascending"
        )

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

    st.divider()

    # -----------------------------------------
    # Top 10 Features Table
    # -----------------------------------------

    st.subheader("Top 10 Features")

    st.dataframe(

        importance.head(10),

        use_container_width=True,

        hide_index=True

    )

    st.divider()

    # -----------------------------------------
    # SHAP Distribution
    # -----------------------------------------

    st.subheader("SHAP Value Distribution")

    fig = px.box(

        shap_df,

        points=False

    )

    fig.update_layout(

        template="plotly_dark",

        height=500

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

    st.divider()

    # -----------------------------------------
    # Complete SHAP Table
    # -----------------------------------------

    st.subheader("Feature Importance Table")

    st.dataframe(

        importance,

        use_container_width=True,

        hide_index=True

    )