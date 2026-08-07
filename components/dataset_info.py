import streamlit as st


def dataset_info(df):

    st.subheader("Dataset Information")

    rows, cols = df.shape

    missing = df.isnull().sum().sum()

    numeric = len(df.select_dtypes(include=["number"]).columns)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Rows",
            f"{rows:,}"
        )

    with c2:
        st.metric(
            "Columns",
            cols
        )

    with c3:
        st.metric(
            "Numeric Columns",
            numeric
        )

    with c4:
        st.metric(
            "Missing Values",
            int(missing)
        )

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Column Names")

    st.write(list(df.columns))