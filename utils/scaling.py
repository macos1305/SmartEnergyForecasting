import joblib
import os
import pandas as pd

MODEL_DIR = "models"

FEATURE_SCALER_PATH = os.path.join(
    MODEL_DIR,
    "feature_scaler.pkl"
)

TARGET_SCALER_PATH = os.path.join(
    MODEL_DIR,
    "target_scaler.pkl"
)


class ScalerManager:

    def __init__(self):

        self.feature_scaler = joblib.load(
            FEATURE_SCALER_PATH
        )

        self.target_scaler = joblib.load(
            TARGET_SCALER_PATH
        )

    def transform_features(self, X):

        return self.feature_scaler.transform(X)

    def inverse_target(self, y):

        y = pd.DataFrame(y)

        return self.target_scaler.inverse_transform(y).flatten()