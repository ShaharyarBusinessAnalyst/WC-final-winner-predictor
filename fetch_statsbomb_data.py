"""
Fetches StatsBomb open-data (free, shot-level event data) for the competitions
used in compute_xg.py. Not committed to the repo — 122MB of small
JSON files. Run this first if you want to regenerate the StatsBomb-derived CSVs.

Source: https://github.com/statsbomb/open-data (StatsBomb Public Data User
Agreement — free for research/personal-project use with attribution).
"""
import json
import os
import urllib.request

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
# (competition_id, season_id): label
COMPETITIONS = {
    (43, 3): "2018 World Cup",
    (43, 106): "2022 World Cup",
    (223, 282): "Copa America 2024",
    (55, 43): "Euro 2020",
    (55, 282): "Euro 2024",
}
TEAMS_OF_INTEREST = {"Argentina", "Spain"}

def fetch(url, path):
    if os.path.exists(path):
        return
    urllib.request.urlretrieve(url, path)

def main():
    os.makedirs("statsbomb/matches", exist_ok=True)
    os.makedirs("statsbomb/events", exist_ok=True)

    match_ids = []
    for (comp, season), label in COMPETITIONS.items():
        path = f"statsbomb/matches/{comp}_{season}.json"
        fetch(f"{BASE}/matches/{comp}/{season}.json", path)
        with open(path, "r", encoding="utf-8") as f:
            matches = json.load(f)
        relevant = [m for m in matches if m["home_team"]["home_team_name"] in TEAMS_OF_INTEREST
                    or m["away_team"]["away_team_name"] in TEAMS_OF_INTEREST]
        print(f"{label}: {len(relevant)} Argentina/Spain matches")
        match_ids.extend(m["match_id"] for m in relevant)

    print(f"\nFetching event data for {len(match_ids)} matches...")
    for mid in match_ids:
        fetch(f"{BASE}/events/{mid}.json", f"statsbomb/events/{mid}.json")
    print("Done. Run compute_xg.py next.")

if __name__ == "__main__":
    main()
