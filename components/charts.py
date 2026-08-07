import plotly.graph_objects as go
import plotly.express as px


def actual_prediction_chart(df):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Actual"],
            mode="lines",
            name="Actual",
            line=dict(
                color="#3B82F6",
                width=2
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Prediction"],
            mode="lines",
            name="Prediction",
            line=dict(
                color="#10B981",
                width=2
            )
        )
    )

    fig.update_layout(

        title="Actual vs Predicted Energy Consumption",

        template="plotly_dark",

        height=500,

        hovermode="x unified",

        legend=dict(
            orientation="h",
            y=1.08
        ),

        margin=dict(
            l=20,
            r=20,
            t=60,
            b=20
        )
    )

    return fig


def prediction_distribution(df):

    sample = df

    if len(df) > 5000:

        sample = df.sample(
            5000,
            random_state=42
        )

    fig = px.histogram(

        sample,

        x="Prediction",

        nbins=50,

        title="Prediction Distribution"

    )

    fig.update_layout(

        template="plotly_dark",

        height=350,

        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20
        )

    )

    return fig


def error_distribution(df):

    data = df.copy()

    data["Error"] = data["Actual"] - data["Prediction"]

    fig = px.histogram(

        data,

        x="Error",

        nbins=40,

        title="Prediction Error Distribution",

        color_discrete_sequence=["#EF4444"]

    )

    fig.update_layout(

        template="plotly_dark",

        height=320,

        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20
        )
    )

    return fig