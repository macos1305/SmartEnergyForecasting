import os
import pandas as pd

from autogluon.tabular import TabularPredictor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

# ==========================================
# Paths
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(BASE_DIR, "models")
RESULT_PATH = os.path.join(BASE_DIR, "results")

TARGET = "use [kW]"

# ==========================================
# Load Data
# ==========================================

train_df = pd.read_csv(os.path.join(DATA_PATH, "train.csv"))
val_df = pd.read_csv(os.path.join(DATA_PATH, "validation.csv"))
test_df = pd.read_csv(os.path.join(DATA_PATH, "test.csv"))

print("Train:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)

# ==========================================
# Combine Train + Validation
# ==========================================

train_data = pd.concat(
    [train_df, val_df],
    ignore_index=True,
)

# ==========================================
# Train AutoGluon
# ==========================================

predictor = TabularPredictor(
    label=TARGET,
    problem_type="regression",
    eval_metric="root_mean_squared_error",
    path=os.path.join(MODEL_PATH, "autogluon_model"),
)

predictor.fit(
    train_data=train_data,
    presets="best_quality",
    time_limit=1800,
    verbosity=2,
)

# ==========================================
# Prediction
# ==========================================

y_pred = predictor.predict(test_df)
y_true = test_df[TARGET]

# ==========================================
# Metrics
# ==========================================

rmse = mean_squared_error(y_true, y_pred, squared=False)
mae = mean_absolute_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)

print("\n========== RESULTS ==========")
print(f"RMSE : {rmse:.6f}")
print(f"MAE  : {mae:.6f}")
print(f"R²   : {r2:.6f}")

print("\nBest Model:", predictor.model_best)

# ==========================================
# Save Predictions
# ==========================================

results = test_df[[TARGET]].copy()

results.rename(
    columns={TARGET: "Actual"},
    inplace=True,
)

results["Predicted"] = y_pred.values

results.to_csv(
    os.path.join(
        RESULT_PATH,
        "autogluon_predictions.csv",
    ),
    index=False,
)

print("\nPredictions saved successfully!")