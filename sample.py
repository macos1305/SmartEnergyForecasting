import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("train.csv")

# Convert time column
df["time"] = pd.to_datetime(df["time"])

# Sort by time
df = df.sort_values("time")

# Plot first 2000 samples for readability
plt.figure(figsize=(12,5))

plt.plot(
    df["time"][:2000],
    df["use [kW]"][:2000],
    color="royalblue",
    linewidth=1
)

plt.title(
    "Temporal Variation of Household Energy Consumption",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Time")
plt.ylabel("Energy Consumption (kW)")

plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    "energy_consumption_trend.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()