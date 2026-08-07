from autogluon.tabular import TabularPredictor

predictor = TabularPredictor.load(
    "models/autogluon_model",
    require_version_match=False,
    require_py_version_match=False
)

print("Loaded successfully!")
print("Best model:", predictor.model_best)