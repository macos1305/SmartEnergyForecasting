import pandas as pd

from utils.inference import SmartEnergyInference

df = pd.read_csv("data/test.csv")

engine = SmartEnergyInference()

prediction = engine.predict(df)

print(prediction[:10])
print(len(prediction))