import streamlit as st
import pandas as pd


def upload_dataset():

    st.subheader("Upload Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is None:
        return None

    try:

        df = pd.read_csv(uploaded_file)

        st.success("Dataset uploaded successfully.")

        return df

    except Exception as e:

        st.error(f"Unable to read file.\n\n{e}")

        return None