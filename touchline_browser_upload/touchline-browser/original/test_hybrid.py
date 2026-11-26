import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent

with (ROOT / "error_analysis.csv").open(
    "r", encoding="utf-8-sig", newline=""
) as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise ValueError("error_analysis.csv contains no records.")

# Apply the rule using only past playing time.
for row in rows:
    actual = float(row["actual"])
    regression = float(row["predicted"])
    baseline = float(row["baseline"])
    past_minutes = float(row["past_avg_minutes"])

    hybrid = 0.0 if past_minutes == 0 else regression

    row["hybrid_prediction"] = hybrid
    row["hybrid_error"] = abs(actual - hybrid)

    # Recalculate all errors for a like-for-like comparison.
    row["model_error"] = abs(actual - regression)
    row["baseline_error"] = abs(actual - baseline)


def compare(label, group):
    if not group:
        return

    count = len(group)

    baseline_mae = sum(r["baseline_error"] for r in group) / count
    regression_mae = sum(r["model_error"] for r in group) / count
    hybrid_mae = sum(r["hybrid_error"] for r in group) / count

    print(f"\n{label} | {count} examples")
    print(f"Baseline MAE:   {baseline_mae:.3f}")
    print(f"Regression MAE: {regression_mae:.3f}")
    print(f"Hybrid MAE:     {hybrid_mae:.3f}")

    if baseline_mae > 0:
        improvement = (
            (baseline_mae - hybrid_mae) / baseline_mae * 100
        )
        print(f"Hybrid MAE reduction vs baseline: {improvement:+.2f}%")


compare("ALL PLAYERS", rows)

for gameweek in sorted({int(r["gameweek"]) for r in rows}):
    compare(
        f"GAMEWEEK {gameweek}",
        [r for r in rows if int(r["gameweek"]) == gameweek]
    )

compare(
    "PLAYERS WITH RECENT MINUTES",
    [r for r in rows if float(r["past_avg_minutes"]) > 0]
)

# Check the rule's downside: players returning after no recent minutes.
returners = [
    r for r in rows
    if float(r["past_avg_minutes"]) == 0
    and float(r["actual"]) != 0
]

print("\nNO RECENT MINUTES, BUT NONZERO ACTUAL POINTS")
print("Examples:", len(returners))

for row in sorted(
    returners,
    key=lambda r: r["hybrid_error"],
    reverse=True
)[:10]:
    print(
        f"GW {row['gameweek']} | {row['player']} | "
        f"actual {float(row['actual']):.0f} | "
        f"regression {float(row['predicted']):.2f} | "
        f"hybrid {row['hybrid_prediction']:.2f}"
    )

output = ROOT / "hybrid_predictions.csv"

with output.open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print("\nSaved:", output)
print("Development comparison only: GW 9-10 informed this rule.")