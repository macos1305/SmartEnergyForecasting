import os
import tensorflow as tf

MODEL_DIR = "models"

CNN_MODEL = os.path.join(
    MODEL_DIR,
    "cnn_bilstm.keras"
)


class CNNPredictor:

    def __init__(self):

        print("Loading CNN-BiLSTM model...")

        self.model = tf.keras.models.load_model(
            CNN_MODEL,
            compile=False
        )

        print("CNN-BiLSTM loaded successfully!")

    def predict(self, X):

        prediction = self.model.predict(
            X,
            verbose=0
        )

        return prediction.flatten()