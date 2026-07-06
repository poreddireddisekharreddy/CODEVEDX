import os

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression

# =====================================
# Create Charts Folder
# =====================================

os.makedirs(
    "charts",
    exist_ok=True
)

# =====================================
# Load Dataset
# =====================================

try:

    df = pd.read_csv(
        "data.csv"
    )

except FileNotFoundError:

    print(
        "data.csv not found"
    )

    exit()

# =====================================
# View Dataset
# =====================================

print(
    "\nCurrent Dataset"
)

print(df)

# =====================================
# Chart 1
# Usage Trend
# =====================================

plt.figure(figsize=(8,5))

plt.plot(
    df["Month"],
    df["Usage"],
    marker="o"
)

plt.title(
    "Utility Usage Trend"
)

plt.xlabel("Month")
plt.ylabel("Usage")

plt.savefig(
    "charts/usage_trend.png"
)

plt.close()

# =====================================
# Features & Labels
# =====================================

X = df[["Month"]]

y = df["Usage"]

# =====================================
# Train Model
# =====================================

model = LinearRegression()

model.fit(
    X,
    y
)

print(
    "\nModel Trained Successfully"
)

# =====================================
# Predict Future Usage
# =====================================

future_month = int(
    input(
        "\nEnter Future Month: "
    )
)

prediction = model.predict(
    [[future_month]]
)

predicted_usage = round(
    prediction[0],
    2
)

print(
    "\nPredicted Usage:",
    predicted_usage
)

# =====================================
# Chart 2
# Prediction Chart
# =====================================

plt.figure(figsize=(8,5))

plt.scatter(
    df["Month"],
    df["Usage"],
    label="Historical Data"
)

plt.scatter(
    future_month,
    predicted_usage,
    label="Prediction"
)

plt.xlabel("Month")
plt.ylabel("Usage")

plt.title(
    "Usage Prediction"
)

plt.legend()

plt.savefig(
    "charts/prediction_chart.png"
)

plt.close()

# =====================================
# Charts Information
# =====================================

print(
    "\nGenerated Charts:"
)

print(
    "charts/usage_trend.png"
)

print(
    "charts/prediction_chart.png"
)