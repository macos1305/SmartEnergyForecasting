from river.drift import ADWIN


class DriftDetector:

    def __init__(self, delta=0.002):
        self.detector = ADWIN(delta=delta)

    def update(self, value):
        """
        Feed one value (typically prediction error) to ADWIN.

        Returns:
            True  -> Drift detected
            False -> No drift
        """
        self.detector.update(value)
        return self.detector.drift_detected

    def reset(self):
        self.detector = ADWIN(delta=0.002)