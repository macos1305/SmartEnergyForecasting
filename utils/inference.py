import numpy as np
import pandas as pd
import streamlit as st

from utils.model_loader import ModelLoader
from utils.sequence import (
    create_sequences,
    SEQUENCE_LENGTH,
)


class SmartEnergyInference:

    def __init__(self):

        self.loader = ModelLoader()

        self.models = self.loader.load_models()

        self.feature_scaler = self.models["feature_scaler"]

        self.target_scaler = self.models["target_scaler"]

        self.pso_weights = np.load(
            "models/pso_weights.npy"
        )

    ########################################################

    def predict(self, dataframe):

        print("Starting inference...")

        ########################################################
        # Copy Data
        ########################################################

        auto_df = dataframe.copy()

        X = dataframe.copy()

        ########################################################
        # Remove target column
        ########################################################

        if "use [kW]" in auto_df.columns:

            auto_df.drop(
                columns=["use [kW]"],
                inplace=True
            )

        if "use [kW]" in X.columns:

            X.drop(
                columns=["use [kW]"],
                inplace=True
            )

        ########################################################
        # Fix Living Room column
        ########################################################

        if "Living room[kW]" in X.columns:

            X.rename(
                columns={
                    "Living room[kW]":
                    "Living room [kW]"
                },
                inplace=True
            )

        ########################################################
        # Remove time for RF/CNN
        ########################################################

        if "time" in X.columns:

            X.drop(
                columns=["time"],
                inplace=True
            )

        ########################################################
        # Validate Columns
        ########################################################

        expected_columns = list(
            self.feature_scaler.feature_names_in_
        )

        missing = [

            col

            for col in expected_columns

            if col not in X.columns

        ]

        if len(missing) > 0:

            raise ValueError(

                "Missing required columns:\n\n"

                + "\n".join(missing)

            )

        ########################################################
        # Reorder
        ########################################################

        X = X[expected_columns]

        ########################################################
        # Scale
        ########################################################

        X_scaled = self.feature_scaler.transform(X)

        print("Feature Scaling Completed")

        ########################################################
        # Random Forest
        ########################################################

        print("Running Random Forest...")

        rf_pred = self.models["rf"].predict(X)

        print(f"RF Predictions: {len(rf_pred)}")

        ########################################################
        # CNN (Optional)
        ########################################################

        print("Preparing CNN sequences...")

        X_seq = create_sequences(
            X_scaled,
            sequence_length=SEQUENCE_LENGTH
        )

        use_cnn = len(X_seq) > 0

        if use_cnn:

            print("Running CNN-BiLSTM...")

            cnn_pred = self.models["cnn"].predict(
                X_seq,
                verbose=0
            ).flatten()

            print(f"CNN Predictions: {len(cnn_pred)}")

        else:

            st.warning(
                f"""
CNN-BiLSTM skipped.

Reason:
Uploaded dataset contains fewer than {SEQUENCE_LENGTH} rows.

Using Random Forest + AutoGluon only.
"""
            )

            cnn_pred = None

        ########################################################
        # AutoGluon
        ########################################################

        print("Running AutoGluon...")

        auto_pred = np.array(
            self.loader.predict_autogluon(auto_df)
        )

        print(f"AutoGluon Predictions: {len(auto_pred)}")

        ########################################################
        # Dynamic Ensemble
        ########################################################

        if use_cnn:

            min_len = min(

                len(rf_pred),

                len(cnn_pred),

                len(auto_pred)

            )

            rf_pred = rf_pred[-min_len:]

            cnn_pred = cnn_pred[-min_len:]

            auto_pred = auto_pred[-min_len:]

            print(f"Aligned Length: {min_len}")

            final_prediction = (

                self.pso_weights[0] * rf_pred +

                self.pso_weights[1] * cnn_pred +

                self.pso_weights[2] * auto_pred

            )

        else:

            min_len = min(

                len(rf_pred),

                len(auto_pred)

            )

            rf_pred = rf_pred[-min_len:]

            auto_pred = auto_pred[-min_len:]

            rf_weight = self.pso_weights[0]

            ag_weight = self.pso_weights[2]

            total = rf_weight + ag_weight

            rf_weight /= total

            ag_weight /= total

            print("Dynamic RF + AutoGluon Ensemble")

            final_prediction = (

                rf_weight * rf_pred +

                ag_weight * auto_pred

            )
                ########################################################
        # Inverse Scaling
        ########################################################

        final_prediction = self.target_scaler.inverse_transform(
            final_prediction.reshape(-1, 1)
        ).flatten()

        print(f"Generated {len(final_prediction)} predictions")

        print("Inference completed successfully!")

        return final_prediction
