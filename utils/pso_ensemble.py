import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "pso_weights.npy")


class PSOEnsemble:
    def __init__(self):
        self.weights = np.load(WEIGHTS_PATH)

    def predict(self, arima_pred, cnn_pred, autogluon_pred):
        arima_pred = np.asarray(arima_pred)
        cnn_pred = np.asarray(cnn_pred)
        autogluon_pred = np.asarray(autogluon_pred)

        ensemble_pred = (
            self.weights[0] * arima_pred +
            self.weights[1] * cnn_pred +
            self.weights[2] * autogluon_pred
        )

        return ensemble_pred


if __name__ == "__main__":
    ensemble = PSOEnsemble()

    print("PSO Weights:")
    print(ensemble.weights)