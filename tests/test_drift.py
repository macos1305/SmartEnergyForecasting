import numpy as np

from utils.drift_detector import DriftDetector

detector = DriftDetector()

# Stable data
stable = np.random.normal(0.2, 0.02, 500)

# Drifted data
drift = np.random.normal(1.2, 0.02, 500)

data = np.concatenate([stable, drift])

for i, value in enumerate(data):

    if detector.update(value):
        print(f"Drift detected at index {i}")
        break