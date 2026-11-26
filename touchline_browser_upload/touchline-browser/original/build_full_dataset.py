import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import csv
import json
import statistics
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import requests


# ---------- Settings ----------

ROOT = Path(__file__).resolve().parent
BASE_URL = "https://fantasy.premierleague.com/api/"
WINDOW = 5
CACHE_HOURS = 6

CACHE = ROOT / "api_cache"
CACHE.mkdir(exist_ok=True)

session = requests.Session()


# ---------- Downloading and caching ----------

def get_data(endpoint, cache_file):
    if cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime

        if age < CACHE_HOURS * 3600:
            return json.loads(cache_file.read_text(encoding="utf-8"))

    for attempt in range(3):
        try:
            # Small pause to avoid sending requests too quickly.
            time.sleep(0.3)

            response = session.get(
                BASE_URL + endpoint,
                timeout=30
            )
            response.raise_for_status()
            data = response.json()

            temporary_file = cache_file.with_suffix(".tmp")
            temporary_file.write_text(
                json.dumps(data),
                encoding="utf-8"
            )
            temporary_file.replace(cache_file)

            return data

        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise

            time.sleep(2 ** (attempt + 1))


def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


# ---------- Load current season information ----------

print("Loading players and fixtures...")

bootstrap = get_data(
    "bootstrap-static/",
    CACHE / "bootstrap.json"
)

# Separate player caches by season because player IDs can change.
first_deadline = bootstrap["events"][0]["deadline_time"]
season = first_deadline[:4]

season_cache = CACHE / season
season_cache.mkdir(exist_ok=True)

fixtures = get_data(
    "fixtures/",
    season_cache / "fixtures.json"
)

fixtures_by_id = {
    fixture["id"]: fixture
    for fixture in fixtures
}

completed_events = {
    event["id"]: event
    for event in bootstrap["events"]
    if event["finished"] and event.get("data_checked", True)
}

players = bootstrap["elements"]

rows = []
failures = []
skipped_windows = 0


# ---------- Build one player's training rows ----------

def build_player_rows(player, history):
    global skipped_windows

    grouped = defaultdict(list)

    for match in history:
        gameweek = int(match["round"])

        if gameweek in completed_events:
            grouped[gameweek].append(match)

    weekly = {}

    for gameweek, matches in grouped.items():
        # Require every recorded fixture in this gameweek to be finished.
        if not all(
            fixtures_by_id.get(match["fixture"], {}).get("finished")
            for match in matches
        ):
            continue

        if any(not match.get("kickoff_time") for match in matches):
            continue

        # Do not silently turn missing expected statistics into zeros.
        if any(
            match.get(field) in (None, "")
            for match in matches
            for field in ("expected_goals", "expected_assists")
        ):
            continue

        weekly[gameweek] = {
            "points": sum(m["total_points"] for m in matches),
            "minutes": sum(m["minutes"] for m in matches),
            "goals": sum(m["goals_scored"] for m in matches),
            "assists": sum(m["assists"] for m in matches),
            "xg": sum(float(m["expected_goals"]) for m in matches),
            "xa": sum(float(m["expected_assists"]) for m in matches),
            "latest_kickoff": max(
                parse_time(m["kickoff_time"]) for m in matches
            )
        }

    player_rows = []

    for target_gw in sorted(weekly):
        if target_gw <= WINDOW:
            continue

        previous_gws = list(range(target_gw - WINDOW, target_gw))

        # Require five consecutive gameweeks with recorded data.
        # Missing records are not automatically assumed to be blanks.
        if any(gw not in weekly for gw in previous_gws):
            skipped_windows += 1
            continue

        past = [weekly[gw] for gw in previous_gws]
        deadline = parse_time(
            completed_events[target_gw]["deadline_time"]
        )

        # Exclude unusual scheduling cases where an input match
        # occurred after the target gameweek's deadline.
        if any(gw["latest_kickoff"] >= deadline for gw in past):
            skipped_windows += 1
            continue

        points = [gw["points"] for gw in past]
        total_minutes = sum(gw["minutes"] for gw in past)

        player_rows.append({
            "season_start": season,
            "player_id": player["id"],
            "player_code": player["code"],
            "player_name": player["web_name"],
            "target_gameweek": target_gw,
            "avg_points_last5": sum(points) / WINDOW,
            "avg_minutes_last5": total_minutes / WINDOW,
            "avg_goals_last5": sum(gw["goals"] for gw in past) / WINDOW,
            "avg_assists_last5": sum(gw["assists"] for gw in past) / WINDOW,
            "avg_xg_last5": sum(gw["xg"] for gw in past) / WINDOW,
            "avg_xa_last5": sum(gw["xa"] for gw in past) / WINDOW,
            "points_std_last5": statistics.pstdev(points),
            "points_per90_last5": (
                sum(points) / total_minutes * 90
                if total_minutes > 0 else None
            ),
            "target_points": weekly[target_gw]["points"]
        })

    return player_rows


# ---------- Process all players ----------

for number, player in enumerate(players, start=1):
    player_id = player["id"]
    name = player["web_name"]

    try:
        details = get_data(
            f"element-summary/{player_id}/",
            season_cache / f"player_{player_id}.json"
        )

        player_rows = build_player_rows(
            player,
            details["history"]
        )

        rows.extend(player_rows)

        print(
            f"[{number}/{len(players)}] "
            f"{name}: {len(player_rows)} training rows"
        )

    except (
        requests.RequestException,
        ValueError,
        KeyError,
        TypeError
    ) as error:
        failures.append({
            "player_id": player_id,
            "player_name": name,
            "error": str(error)
        })

        print(f"[{number}/{len(players)}] {name}: FAILED")


# ---------- Save the dataset ----------

rows.sort(
    key=lambda row: (
        row["target_gameweek"],
        row["player_id"]
    )
)

output_file = ROOT / "training_data.csv"

if rows:
    with output_file.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nDATASET SAVED")
    print("File:", output_file)
    print("Training rows:", len(rows))
    print(
        "Players represented:",
        len({row["player_id"] for row in rows})
    )
else:
    print("\nNo training rows could be created.")
    print("Any existing training_data.csv was left unchanged.")

report_file = ROOT / "dataset_report.json"

report_file.write_text(
    json.dumps(
        {
            "created_at": datetime.now().astimezone().isoformat(),
            "cache_hours": CACHE_HOURS,
            "players_requested": len(players),
            "training_rows": len(rows),
            "skipped_windows": skipped_windows,
            "failed_players": failures
        },
        indent=4
    ),
    encoding="utf-8"
)

print("Failed players:", len(failures))
print("Skipped incomplete or unsafe windows:", skipped_windows)
print("Report saved to:", report_file)