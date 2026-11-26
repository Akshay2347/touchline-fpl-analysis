import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent

# ---------- Read the dataset ----------

data = pd.read_csv(ROOT / "training_data.csv")

# These are the only columns the model receives as inputs.
features = [
    "avg_points_last5",
    "avg_minutes_last5",
    "avg_goals_last5",
    "avg_assists_last5",
    "avg_xg_last5",
    "avg_xa_last5",
    "points_std_last5"
]

target = "target_points"

# Stop if unexpected data problems exist.
required = features + [target, "target_gameweek", "player_id"]

if data[required].isna().any().any():
    raise ValueError("Missing required values. Send me this error.")

if not np.isfinite(data[features + [target]].to_numpy()).all():
    raise ValueError("Invalid numeric values found.")

if data["season_start"].nunique() != 1:
    raise ValueError("This first script expects one season.")

if data.duplicated(["player_id", "target_gameweek"]).any():
    raise ValueError("Duplicate player-gameweek rows found.")

# ---------- Split by time, not randomly ----------

gameweeks = sorted(data["target_gameweek"].unique())

if len(gameweeks) < 4:
    raise ValueError("We need at least four target gameweeks.")

test_gameweeks = gameweeks[-2:]
train_gameweeks = gameweeks[:-2]

train = data[data["target_gameweek"].isin(train_gameweeks)].copy()
test = data[data["target_gameweek"].isin(test_gameweeks)].copy()

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

print("Training gameweeks:", [int(gw) for gw in train_gameweeks])
print("Testing gameweeks:", [int(gw) for gw in test_gameweeks])
print("Training rows:", len(train))
print("Testing rows:", len(test))

# ---------- Train the model ----------

model = LinearRegression()
model.fit(X_train, y_train)

# Predict historical test results without training on their targets.
predictions = model.predict(X_test)

# Baseline: simply predict the player's recent average.
baseline_predictions = test["avg_points_last5"].to_numpy()

# ---------- Evaluate ----------

model_mae = mean_absolute_error(y_test, predictions)
baseline_mae = mean_absolute_error(y_test, baseline_predictions)

print("\nRESULTS — lower MAE is better")
print(f"Recent-average baseline MAE: {baseline_mae:.3f}")
print(f"Linear regression MAE:       {model_mae:.3f}")

difference = baseline_mae - model_mae

if difference > 0:
    print(f"Regression reduced MAE by {difference:.3f} points.")
elif difference < 0:
    print(f"Regression increased MAE by {-difference:.3f} points.")
else:
    print("Both methods had the same MAE.")

# ---------- Save every test prediction ----------

results = test[
    ["player_id", "player_name", "target_gameweek", target]
].copy()

results["baseline_prediction"] = baseline_predictions
results["model_prediction"] = predictions
results["baseline_absolute_error"] = abs(
    results[target] - results["baseline_prediction"]
)
results["model_absolute_error"] = abs(
    results[target] - results["model_prediction"]
)

results.to_csv(
    ROOT / "test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nRESULTS BY GAMEWEEK")
for gameweek, group in results.groupby("target_gameweek"):
    print(
        f"GW {gameweek}: "
        f"baseline MAE = {group['baseline_absolute_error'].mean():.3f}, "
        f"regression MAE = {group['model_absolute_error'].mean():.3f}"
    )

# Also evaluate players who had recently played.
# This avoids relying only on a score helped by many inactive players.
active = test["avg_minutes_last5"].to_numpy() > 0

if active.any():
    print("\nPLAYERS WITH MINUTES IN THE PREVIOUS FIVE GAMEWEEKS")
    print(
        "Baseline MAE:",
        round(mean_absolute_error(
            y_test.to_numpy()[active],
            baseline_predictions[active]
        ), 3)
    )
    print(
        "Regression MAE:",
        round(mean_absolute_error(
            y_test.to_numpy()[active],
            predictions[active]
        ), 3)
    )

# Preserve the evaluated model and its exact input-column order.
joblib.dump(
    {
        "model": model,
        "features": features,
        "train_gameweeks": [int(gw) for gw in train_gameweeks],
        "test_gameweeks": [int(gw) for gw in test_gameweeks]
    },
    ROOT / "linear_regression_model.joblib"
)

print("\nSaved: test_predictions.csv")
print("Saved: linear_regression_model.joblib")