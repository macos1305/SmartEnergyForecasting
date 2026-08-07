import os
import joblib
import numpy as np

MODEL_DIR = "models"

ARIMA_MODEL = os.path.join(
    MODEL_DIR,
    "arima.pkl"
)

RF_MODEL = os.path.join(
    MODEL_DIR,
    "random_forest.pkl"
)


class ARIMARFPredictor:

    def __init__(self):

        print("Loading ARIMA model...")
        self.arima = joblib.load(ARIMA_MODEL)

        print("Loading Random Forest...")
        self.rf = joblib.load(RF_MODEL)

        print("ARIMA-RF models loaded successfully!")

    def predict(self, X):

        """
        Predict using trained Random Forest.
        X should already be preprocessed and scaled
        exactly as during training.
        """

        prediction = self.rf.predict(X)

        return prediction