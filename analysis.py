import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("data/movies_cleaned.csv")

features = [
    "budget", "popularity", "runtime",
    "vote_average", "vote_count", "release_year", "genres"
]

X = df[features]
y = df["revenue"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preprocess = ColumnTransformer([
    ("num", StandardScaler(), [
        "budget", "popularity", "runtime",
        "vote_average", "vote_count", "release_year"
    ]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["genres"])
])

model = Pipeline([
    ("preprocess", preprocess),
    ("model", RandomForestRegressor(random_state=42))
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("Model Performance")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2:", r2)

results = df.loc[X_test.index].copy()
results["actual_revenue"] = y_test
results["predicted_revenue"] = predictions
results["error"] = abs(results["actual_revenue"] - results["predicted_revenue"])

wrong = results.sort_values("error", ascending=False).head(5)

print("\nFive largest errors:")
print(wrong[[
    "title", "budget", "genres",
    "actual_revenue", "predicted_revenue", "error"
]])

wrong.to_csv("data/five_wrong_predictions.csv", index=False)

plt.scatter(y_test, predictions)
plt.xlabel("Actual Revenue")
plt.ylabel("Predicted Revenue")
plt.title("Actual vs Predicted Revenue")
plt.savefig("actual_vs_predicted.png")
plt.show()