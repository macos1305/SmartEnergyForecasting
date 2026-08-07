import os
import joblib
import tensorflow as tf
from autogluon.tabular import TabularPredictor

# Absolute path to project/models
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

class ModelLoader:

    def __init__(self):
        self.models = {}

    # ======================================================
    # Load All Models
    # ======================================================

    def load_models(self):

        if self.models:
            return self.models

        print("Loading ARIMA...")
        self.models["arima"] = joblib.load(
            os.path.join(MODEL_DIR, "arima.pkl")
        )

        print("Loading Random Forest...")
        self.models["rf"] = joblib.load(
            os.path.join(MODEL_DIR, "random_forest.pkl")
        )

        print("Loading CNN-BiLSTM...")
        self.models["cnn"] = tf.keras.models.load_model(
            os.path.join(MODEL_DIR, "cnn_bilstm.keras"),
            compile=False
        )

        print("Loading AutoGluon...")
        self.models["autogluon"] = TabularPredictor.load(
            os.path.join(MODEL_DIR, "autogluon_model"),
            require_version_match=False,
            require_py_version_match=False
        )

        print("Loading Feature Scaler...")
        self.models["feature_scaler"] = joblib.load(
            os.path.join(MODEL_DIR, "feature_scaler.pkl")
        )

        print("Loading Target Scaler...")
        self.models["target_scaler"] = joblib.load(
            os.path.join(MODEL_DIR, "target_scaler.pkl")
        )

        print("All models loaded successfully!")

        return self.models

    # ======================================================
    # ARIMA-RF Prediction
    # ======================================================

    def predict_arima_rf(self, X):

        arima = self.models["arima"]
        rf = self.models["rf"]

        # ARIMA Forecast
        arima_forecast = arima.forecast(len(X))

        # RF predicts residuals
        residual_prediction = rf.predict(X)

        # Final Hybrid Prediction
        prediction = arima_forecast + residual_prediction

        return prediction

    # ======================================================
    # CNN-BiLSTM Prediction
    # ======================================================

    def predict_cnn(self, X):

        cnn = self.models["cnn"]

        prediction = cnn.predict(
            X,
            verbose=0
        )

        return prediction.flatten()

    # ======================================================
    # AutoGluon Prediction
    # ======================================================

    def predict_autogluon(self, dataframe):

        predictor = self.models["autogluon"]

        prediction = predictor.predict(dataframe)

        return prediction.to_numpy()
    # ======================================================
    # Feature Scaler
    # ======================================================

    def scale_features(self, X):

        scaler = self.models["feature_scaler"]

        return scaler.transform(X)

    # ======================================================
    # Target Inverse Scaling
    # ======================================================

    def inverse_scale_target(self, y):

        scaler = self.models["target_scaler"]

        return scaler.inverse_transform(y.reshape(-1, 1)).flatten()