import statistics
import json
from pathlib import Path

history_file = Path(__file__).with_name("player_411_history.json")

with history_file.open("r", encoding="utf-8") as file:
    player_details = json.load(file)

history = player_details["history"]
window = int(input("Analyse how many recent matches? (3, 5 or 10): "))

if window not in [3, 5, 10]:
    print("Please choose 3, 5 or 10.")
    raise SystemExit

recent_matches = history[-window:]

total_points = 0
total_minutes = 0

for match in recent_matches:
    total_points += match["total_points"]
    total_minutes += match["minutes"]

average = total_points / len(recent_matches)

print("Matches analysed:", len(recent_matches))
print("Total points:", total_points)
print("Total minutes:", total_minutes)
print(f"Average points: {average:.2f}") 
if total_minutes > 0:
    points_per_90 = (total_points / total_minutes) * 90
    print(f"Points per 90 minutes: {points_per_90:.2f}")
else:
    print("Points per 90 minutes: N/A — no minutes played")


points_list = []

for match in recent_matches:
    points_list.append(match["total_points"])

consistency = statistics.pstdev(points_list)

print("Recent points:", points_list)
print(f"Points standard deviation: {consistency:.2f}")