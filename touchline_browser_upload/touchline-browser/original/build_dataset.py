import json
from pathlib import Path

history_file = Path(__file__).with_name("player_411_history.json")

with history_file.open("r", encoding="utf-8") as file:
    data = json.load(file)

history = sorted(data["history"], key=lambda match: match["round"])

past_matches = history[:5]
next_match = history[5]

total = 0
for match in past_matches:
    total += match["total_points"]

recent_average = total / len(past_matches)
actual_points = next_match["total_points"]

print("Input gameweeks:", [match["round"] for match in past_matches])
print("Input: recent average =", recent_average)
print("Target gameweek:", next_match["round"])
print("Target: actual points =", actual_points)