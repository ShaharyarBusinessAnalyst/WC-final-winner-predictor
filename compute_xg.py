"""
Computes match stats for Argentina and Spain from StatsBomb event data:
xG, goals, possession, pass accuracy, tackle win rate, interceptions,
clearances, corners, shots, shots on target.

Excludes penalty shootout kicks (period 5) from all stats — those aren't
a signal of run-of-play performance. Goals come from the official match
result rather than summed shot outcomes, since own goals aren't "Shot"
events in StatsBomb's schema and would otherwise be missed.
"""
import json
import glob
from collections import defaultdict
import pandas as pd
import os

match_meta = {}
for f in glob.glob("statsbomb/matches/*.json"):
    comp_season = f.split("/")[-1].replace(".json", "")
    with open(f, "r", encoding="utf-8") as file:
        for m in json.load(file):
            match_meta[m["match_id"]] = {
            "home_team": m["home_team"]["home_team_name"],
            "away_team": m["away_team"]["away_team_name"],
            "home_score": m["home_score"],
            "away_score": m["away_score"],
            "competition_season": comp_season,
            "date": m["match_date"],
        }

xg_rows, extra_rows, poss_rows = [], [], []

for path in sorted(glob.glob("statsbomb/events/*.json")):
    match_id = int(os.path.splitext(os.path.basename(path))[0])
    if match_id not in match_meta:
        continue
    meta = match_meta[match_id]
    home, away = meta["home_team"], meta["away_team"]
    with open(path, "r", encoding="utf-8") as file:
        events = json.load(file)

    xg = defaultdict(float)
    corners, shots, sot = defaultdict(int), defaultdict(int), defaultdict(int)
    poss, passes, pass_ok = defaultdict(int), defaultdict(int), defaultdict(int)
    tackles, tackles_won = defaultdict(int), defaultdict(int)
    interceptions, clearances = defaultdict(int), defaultdict(int)

    for e in events:
        if e.get("period") == 5:
            continue
        team = e.get("team", {}).get("name")
        etype = e.get("type", {}).get("name")
        pt = e.get("possession_team", {}).get("name")
        if pt:
            poss[pt] += 1

        if etype == "Shot":
            xg[team] += e["shot"].get("statsbomb_xg", 0.0)
            shots[team] += 1
            if e["shot"].get("outcome", {}).get("name") in ("Goal", "Saved"):
                sot[team] += 1
        elif etype == "Pass":
            passes[team] += 1
            if "outcome" not in e.get("pass", {}):
                pass_ok[team] += 1
            if e.get("pass", {}).get("type", {}).get("name") == "Corner":
                corners[team] += 1
        elif etype == "Duel" and e.get("duel", {}).get("type", {}).get("name") == "Tackle":
            tackles[team] += 1
            if e.get("duel", {}).get("outcome", {}).get("name", "") in ("Won", "Success", "Success In Play", "Success Out"):
                tackles_won[team] += 1
        elif etype == "Interception":
            interceptions[team] += 1
        elif etype == "Clearance":
            clearances[team] += 1

    xg_rows.append({
        "match_id": match_id, "date": meta["date"], "competition_season": meta["competition_season"],
        "home_team": home, "home_goals": meta["home_score"], "home_xg": round(xg[home], 2),
        "away_team": away, "away_goals": meta["away_score"], "away_xg": round(xg[away], 2),
    })
    extra_rows.append({
        "match_id": match_id, "home": home, "away": away,
        "home_corners": corners[home], "away_corners": corners[away],
        "home_shots": shots[home], "away_shots": shots[away],
        "home_sot": sot[home], "away_sot": sot[away],
    })
    tot_poss = poss[home] + poss[away]
    poss_rows.append({
        "match_id": match_id, "home": home, "away": away,
        "home_poss": round(100 * poss[home] / tot_poss, 1) if tot_poss else None,
        "away_poss": round(100 * poss[away] / tot_poss, 1) if tot_poss else None,
        "home_pass_acc": round(100 * pass_ok[home] / passes[home], 1) if passes[home] else None,
        "away_pass_acc": round(100 * pass_ok[away] / passes[away], 1) if passes[away] else None,
        "home_tackles": tackles[home], "home_tackles_won": tackles_won[home],
        "away_tackles": tackles[away], "away_tackles_won": tackles_won[away],
        "home_interceptions": interceptions[home], "away_interceptions": interceptions[away],
        "home_clearances": clearances[home], "away_clearances": clearances[away],
    })

xg_df = pd.DataFrame(xg_rows).sort_values("date")
xg_df.to_csv("data/statsbomb_xg_matches.csv", index=False)
pd.DataFrame(extra_rows).to_csv("data/statsbomb_extra_stats.csv", index=False)
pd.DataFrame(poss_rows).to_csv("data/statsbomb_possession_defense.csv", index=False)

print(f"{len(xg_df)} matches processed\n")
for team in ["Argentina", "Spain"]:
    xg_for = goals_for = n = 0
    for _, r in xg_df.iterrows():
        if r.home_team == team:
            xg_for += r.home_xg; goals_for += r.home_goals; n += 1
        elif r.away_team == team:
            xg_for += r.away_xg; goals_for += r.away_goals; n += 1
    print(f"{team}: {n} matches, xG {xg_for:.2f} ({xg_for/n:.2f}/gm), "
          f"goals {goals_for} ({goals_for/n:.2f}/gm), diff {goals_for-xg_for:+.2f}")
