import pandas as pd

from utils.model_loader import ModelLoader

from utils.explainability import Explainability
print("Loading models...")
loader = ModelLoader()

models = loader.load_models()

print("Models loaded")

rf = models["rf"]

print("Reading dataset...")
df = pd.read_csv("data/test.csv").head(5)

# Remove target
if "use [kW]" in df.columns:
    df = df.drop(columns=["use [kW]"])

# Remove raw time column
if "time" in df.columns:
    df = df.drop(columns=["time"])

# Match training feature order
expected = models["feature_scaler"].feature_names_in_

df = df[expected]
print("Creating explainer...")
explainer = Explainability(rf)

print("Calculating SHAP...")
shap_values, X = explainer.explain(df)

print("Done!")

print(type(shap_values))
print(shap_values.shape)
print(X.shape)