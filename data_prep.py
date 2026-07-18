"""
Builds the modeling panel from raw match results.

Loads international results (1872-2026), patches a couple of rows the
source feed hadn't caught up on yet, reshapes to one row per team per
match, and adds tournament-tier and recency weights.
"""
import pandas as pd
import numpy as np

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RESULTS_PATH = os.path.join(BASE_DIR, "data", "results.csv")
SHOOTOUTS_PATH = os.path.join(BASE_DIR, "data", "shootouts.csv")

TODAY = pd.Timestamp("2026-07-15")

df = pd.read_csv(RESULTS_PATH, parse_dates=["date"])
shootouts = pd.read_csv(SHOOTOUTS_PATH, parse_dates=["date"])

# Source feed lags real-world results by a day or so — patch known results.
# Semifinal: England 1-2 Argentina (Atlanta, 2026-07-15)
mask_sf = (df.date == "2026-07-15") & (df.home_team == "England") & (df.away_team == "Argentina")
df.loc[mask_sf, ["home_score", "away_score"]] = [1, 2]
assert mask_sf.sum() == 1, "semifinal row not found or matched more than once"

mask_3rd = (df.date == "2026-07-18") & (df.home_team == "France") & (df.away_team.isna())
df.loc[mask_3rd, "away_team"] = "England"

mask_final = (df.date == "2026-07-19") & (df.home_team == "Spain") & (df.away_team.isna())
df.loc[mask_final, "away_team"] = "Argentina"

print(f"Patched {mask_sf.sum()} semifinal row, {mask_3rd.sum()} 3rd-place row, {mask_final.sum()} final row")

future_fixtures = df[df.home_score.isna()].copy()
df = df[df.home_score.notna()].copy()
df["home_score"] = df.home_score.astype(int)
df["away_score"] = df.away_score.astype(int)

# Tournament tier weight, similar to Elo-style football rating systems.
def tier_weight(tournament: str) -> float:
    t = tournament.lower()
    if "world cup" in t and "qualif" not in t:
        return 60.0
    if any(k in t for k in ["euro", "copa américa", "copa america", "africa cup",
                             "gold cup", "asian cup", "confederations cup"]):
        return 50.0
    if "qualif" in t:
        return 40.0
    if "friendly" in t:
        return 20.0
    return 30.0

df["tier_weight"] = df["tournament"].apply(tier_weight)

# Recency weight: exponential decay, 2-year half-life.
HALF_LIFE_DAYS = 730
df["days_ago"] = (TODAY - df["date"]).dt.days
df["recency_weight"] = 0.5 ** (df["days_ago"] / HALF_LIFE_DAYS)
df["weight"] = df["tier_weight"] * df["recency_weight"]

# Reshape to team-perspective long panel (2 rows per match).
home_rows = df.rename(columns={
    "home_team": "team", "away_team": "opponent",
    "home_score": "goals_for", "away_score": "goals_against",
}).copy()
home_rows["is_home"] = np.where(df["neutral"], False, True)

away_rows = df.rename(columns={
    "away_team": "team", "home_team": "opponent",
    "away_score": "goals_for", "home_score": "goals_against",
}).copy()
away_rows["is_home"] = False

keep_cols = ["date", "team", "opponent", "goals_for", "goals_against",
             "is_home", "tournament", "neutral", "weight"]
panel = pd.concat([home_rows[keep_cols], away_rows[keep_cols]], ignore_index=True)
panel = panel.sort_values("date").reset_index(drop=True)

panel.to_csv("data/panel.csv", index=False)
future_fixtures.to_csv("data/upcoming_fixtures.csv", index=False)
print(f"\npanel.csv: {len(panel):,} team-match rows written to data/panel.csv")
print(f"Teams in panel: {panel.team.nunique()}")

# Descriptive stats, for context, not modeling.
def recent_form(team, n=10):
    sub = panel[panel.team == team].sort_values("date").tail(n)
    w = (sub.goals_for > sub.goals_against).sum()
    d = (sub.goals_for == sub.goals_against).sum()
    l = (sub.goals_for < sub.goals_against).sum()
    gf, ga = sub.goals_for.mean(), sub.goals_against.mean()
    return f"last {n}: {w}W {d}D {l}L | avg {gf:.2f} scored, {ga:.2f} conceded"

wc26 = panel[(panel.tournament == "FIFA World Cup") & (panel.date >= "2026-06-01")]
h2h = panel[(panel.team == "Argentina") & (panel.opponent == "Spain")].sort_values("date")

with open("data/summary.md", "w") as f:
    f.write("# Descriptive context\n\n")
    f.write(f"Argentina overall form: {recent_form('Argentina')}\n\n")
    f.write(f"Spain overall form: {recent_form('Spain')}\n\n")
    f.write("## This tournament (2026 WC) so far\n\n")
    for team in ["Argentina", "Spain"]:
        sub = wc26[wc26.team == team]
        f.write(f"- {team}: {sub.goals_for.sum()} scored, {sub.goals_against.sum()} conceded "
                f"across {len(sub)} matches\n")
    f.write("\n## Head-to-head (all-time, from Argentina's perspective)\n\n")
    f.write(h2h[["date", "opponent", "goals_for", "goals_against"]].to_string(index=False))
    f.write("\n")

print("\ndata/summary.md written. Preview:\n")
print(open("data/summary.md").read())
