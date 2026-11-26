import requests
import json
from pathlib import Path

data_file = Path(__file__).with_name("fpl_data.json")

with data_file.open("r", encoding="utf-8") as file:
    data = json.load(file)

for player in data["elements"]:
    if "haaland" in player["web_name"].lower():
        print("Player:", player["web_name"])
        print("ID:", player["id"])
        print("Season points:", player["total_points"])
        player_id = player["id"]
        url = f"https://fantasy.premierleague.com/api/element-summary/{player_id}/"

        response = requests.get(url, timeout=20)
        response.raise_for_status()
        player_details = response.json()

        history = player_details["history"]

        print("Match records fetched:", len(history))

        for match in history:
            gameweek = match["round"]
            points = match["total_points"]
            minutes = match["minutes"]
            goals = match["goals_scored"]

            print(f"GW {gameweek}: {points} points | {minutes} minutes | {goals} goals")

        recent_matches = history[-5:]
        total = 0

        for match in recent_matches:
            total += match["total_points"]

        average = total / len(recent_matches)
        print(f"\nLast 5 matches average: {average:.2f} points")

        history_file = Path(__file__).with_name(
            f"player_{player_id}_history.json"
        )

        with history_file.open("w", encoding="utf-8") as file:
            json.dump(player_details, file, indent=4)

        print("History saved to:", history_file)
