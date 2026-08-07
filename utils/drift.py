from river.drift import ADWIN


class DriftDetector:

    def __init__(self):

        self.detector = ADWIN()

    def update(self, value):

        self.detector.update(value)

        return self.detector.drift_detected