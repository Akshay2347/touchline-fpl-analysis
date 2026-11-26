import json
from pathlib import Path

data_file = Path(__file__).with_name("fpl_data.json")

with data_file.open("r", encoding="utf-8") as file:
    data = json.load(file)

players = data["elements"]

# Match each club's ID to its name.
teams = {team["id"]: team["name"] for team in data["teams"]}



while True:
    search = input("\nEnter a player name (or 'exit'): ").strip().lower()

    if search == "exit":
        print("Goodbye!")
        break

    if not search:
        print("Please enter a name.")
        continue

    found = False

    for player in players:
        full_name = f"{player['first_name']} {player['second_name']}"
        searchable_name = f"{full_name} {player['web_name']}".lower()

        if search in searchable_name:
            found = True

            print(f"\nPlayer: {full_name}")
            print(f"Club: {teams[player['team']]}")
            print(f"Price: GBP {player['now_cost'] / 10:.1f}m")
            print(f"Points: {player['total_points']}")
            print(f"Goals: {player['goals_scored']}")
            print(f"Assists: {player['assists']}")
            print(f"Minutes: {player['minutes']}")

    if not found:
        print("No matching player found.")