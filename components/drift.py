import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


def drift_dashboard(drift):

    total = len(drift)

    detected = int(drift["Drift"].sum())

    rate = (detected / total * 100) if total else 0

    latest = "Detected" if drift["Drift"].iloc[-1] else "Stable"

    recommendation = (
        "Retraining Recommended"
        if detected > 0
        else "No Retraining Required"
    )

    # --------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Current Status", latest)

    c2.metric("Drift Events", detected)

    c3.metric("Detection Rate", f"{rate:.2f}%")

    c4.metric("Recommendation", recommendation)

    st.divider()

    # --------------------------------------------------
    # Timeline
    # --------------------------------------------------

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=drift["Index"],

            y=drift["Prediction"],

            mode="lines",

            name="Prediction"

        )

    )

    drift_points = drift[drift["Drift"]]

    if not drift_points.empty:

        fig.add_trace(

            go.Scatter(

                x=drift_points["Index"],

                y=drift_points["Prediction"],

                mode="markers",

                marker=dict(
                    size=10,
                    color="red"
                ),

                name="Drift"

            )

        )

    fig.update_layout(

        title="Prediction Drift Timeline",

        template="plotly_dark",

        height=450

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # --------------------------------------------------
    # Recent Events
    # --------------------------------------------------

    st.subheader("Recent Drift Events")

    events = drift[drift["Drift"]]

    if events.empty:

        st.success("No drift detected.")

    else:

        st.dataframe(
            events.tail(20),
            use_container_width=True,
            hide_index=True
        )