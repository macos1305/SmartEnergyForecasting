import pandas as pd
import numpy as np


def optimize_memory(df):
    """
    Reduce dataframe memory usage.
    """

    for col in df.columns:

        if df[col].dtype == "float64":
            df[col] = df[col].astype("float32")

        elif df[col].dtype == "int64":
            df[col] = df[col].astype("int32")

    return df


def remove_empty_rows(df):
    """
    Remove completely empty rows.
    """

    return df.dropna(how="all").reset_index(drop=True)


def remove_duplicates(df):
    """
    Remove duplicate rows.
    """

    return df.drop_duplicates().reset_index(drop=True)


def convert_timestamp(df):
    """
    Convert UNIX timestamp into datetime.
    """

    if "time" in df.columns:

        df["time"] = pd.to_datetime(
            df["time"],
            unit="s",
            errors="coerce"
        )

    return df


def drop_unused_columns(df):
    """
    Remove categorical columns not used by the models.
    """

    cols = ["icon", "summary"]

    existing = [c for c in cols if c in df.columns]

    return df.drop(columns=existing)


def fill_missing(df):
    """
    Handle missing values.
    """

    df = df.ffill()
    df = df.bfill()

    return df


def clip_outliers(df):
    """
    Clip numeric columns using IQR.
    """

    numeric = df.select_dtypes(include=np.number).columns

    for col in numeric:

        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        df[col] = df[col].clip(lower, upper)

    return df


def preprocess(df):
    """
    Complete preprocessing pipeline.
    """

    df = optimize_memory(df)

    df = remove_empty_rows(df)

    df = remove_duplicates(df)

    df = convert_timestamp(df)

    df = drop_unused_columns(df)

    df = fill_missing(df)

    df = clip_outliers(df)

    return df
# utils/preprocessing.py

def prepare_features(df, expected_columns):
    X = df.copy()

    if "use [kW]" in X.columns:
        X.drop(columns=["use [kW]"], inplace=True)

    if "time" in X.columns:
        X.drop(columns=["time"], inplace=True)

    if "Living room[kW]" in X.columns:
        X.rename(
            columns={"Living room[kW]": "Living room [kW]"},
            inplace=True
        )

    return X[expected_columns]