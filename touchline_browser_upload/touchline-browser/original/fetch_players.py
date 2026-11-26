import json
from pathlib import Path
import requests

url = "https://fantasy.premierleague.com/api/bootstrap-static/"

response = requests.get(url, timeout=30)
response.raise_for_status()

data = response.json()
players = data["elements"]

print("Players fetched:", len(players))

for player in players[:5]:
    name = player["web_name"]
    price = player["now_cost"] / 10
    points = player["total_points"]

    print(f"{name} | £{price:.1f}m | {points} points")
    output_file = Path(__file__).with_name("fpl_data.json")

with output_file.open("w", encoding="utf-8") as file:
    json.dump(data, file, indent=2, ensure_ascii=False)

print("Data saved to:", output_file)