import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent


def read_csv(filename):
    with (ROOT / filename).open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


# Read existing files. No downloads or retraining.
predictions = read_csv("test_predictions.csv")
training_data = read_csv("training_data.csv")

# Match each prediction with its past-only playing-time feature.
lookup = {}

for row in training_data:
    key = (row["player_id"], row["target_gameweek"])

    if key in lookup:
        raise ValueError(f"Duplicate dataset row: {key}")

    lookup[key] = row

records = []

for row in predictions:
    key = (row["player_id"], row["target_gameweek"])

    if key not in lookup:
        raise ValueError(f"Prediction has no matching dataset row: {key}")

    actual = float(row["target_points"])
    predicted = float(row["model_prediction"])
    baseline = float(row["baseline_prediction"])
    minutes = float(lookup[key]["avg_minutes_last5"])

    records.append({
        "player": row["player_name"],
        "gameweek": int(row["target_gameweek"]),
        "past_avg_minutes": minutes,
        "actual": actual,
        "predicted": predicted,
        "baseline": baseline,
        "model_error": abs(actual - predicted),
        "baseline_error": abs(actual - baseline),
        "signed_error": predicted - actual
    })


def report(label, group):
    print(f"\n{label} | {len(group)} examples")

    if not group:
        print("No matching examples.")
        return

    count = len(group)

    model_mae = sum(r["model_error"] for r in group) / count
    baseline_mae = sum(r["baseline_error"] for r in group) / count

    # Extra sanity check: what if we always predicted zero?
    zero_mae = sum(abs(r["actual"]) for r in group) / count

    bias = sum(r["signed_error"] for r in group) / count
    within_two = sum(r["model_error"] <= 2 for r in group) / count

    print(f"Regression MAE:     {model_mae:.3f}")
    print(f"Recent-average MAE: {baseline_mae:.3f}")
    print(f"Always-zero MAE:    {zero_mae:.3f}")
    print(f"Regression bias:   {bias:+.3f}")
    print(f"Within 2 points:   {within_two:.1%}")

    difference = baseline_mae - model_mae

    if difference > 0:
        print(f"Regression wins by {difference:.3f} MAE points.")
    elif difference < 0:
        print(f"Baseline wins by {-difference:.3f} MAE points.")
    else:
        print("Tie.")


# Groups use only minutes from BEFORE the target gameweek.
report("ALL PLAYERS", records)

report(
    "NO MINUTES IN PREVIOUS FIVE GAMEWEEKS",
    [r for r in records if r["past_avg_minutes"] == 0]
)

report(
    "SOME RECENT MINUTES, BELOW 60 PER GAMEWEEK",
    [r for r in records if 0 < r["past_avg_minutes"] < 60]
)

report(
    "AT LEAST 60 MINUTES PER GAMEWEEK RECENTLY",
    [r for r in records if r["past_avg_minutes"] >= 60]
)

print("\n10 BIGGEST REGRESSION ERRORS")

worst = sorted(
    records,
    key=lambda r: r["model_error"],
    reverse=True
)[:10]

for row in worst:
    print(
        f"GW {row['gameweek']} | {row['player']} | "
        f"actual {row['actual']:.0f} | "
        f"model {row['predicted']:.2f} | "
        f"baseline {row['baseline']:.2f} | "
        f"model error {row['model_error']:.2f}"
    )

if records:
    output = ROOT / "error_analysis.csv"

    with output.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print("\nSaved:", output)