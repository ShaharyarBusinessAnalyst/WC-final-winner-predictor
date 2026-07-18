"""
Backtests the model two ways:
  1. Four historical finals (2010, 2014, 2018, 2022) - refits the model using
     only data available before each match, sanity-checks against the real
     outcome. Small-N, a sanity check rather than statistical validation.
  2. Large-scale: fits once on pre-2023 data, scores ~3,280 real matches from
     2023-2026 via Brier score, against a naive base-rate baseline. This is
     the real validation.

Run: python backtest.py
"""
import pandas as pd
import numpy as np
from scipy.stats import poisson
from model import fit_team_strengths, expected_goals, simulate_final


def tier_weight(t: str) -> float:
    t = t.lower()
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


def build_panel(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    df = df[df.date < cutoff].copy()
    df["home_score"] = df.home_score.astype(int)
    df["away_score"] = df.away_score.astype(int)
    df["tier_weight"] = df.tournament.apply(tier_weight)
    df["days_ago"] = (cutoff - df.date).dt.days
    df["recency_weight"] = 0.5 ** (df.days_ago / 730)
    df["weight"] = df.tier_weight * df.recency_weight
    home = df.rename(columns={"home_team": "team", "away_team": "opponent",
                               "home_score": "goals_for", "away_score": "goals_against"}).copy()
    home["is_home"] = np.where(df.neutral, False, True)
    away = df.rename(columns={"away_team": "team", "home_team": "opponent",
                               "away_score": "goals_for", "home_score": "goals_against"}).copy()
    away["is_home"] = False
    cols = ["team", "opponent", "goals_for", "goals_against", "is_home", "weight"]
    return pd.concat([home[cols], away[cols]], ignore_index=True)


def backtest_final(df_all, team_a, team_b, cutoff_str, actual_summary, penalty_edge=0.5):
    cutoff = pd.Timestamp(cutoff_str)
    panel = build_panel(df_all, cutoff)
    strengths, home_adv = fit_team_strengths(panel)
    la, lb = expected_goals(strengths, home_adv, team_a, team_b, neutral=True)
    r = simulate_final(la, lb, penalty_edge_a=penalty_edge, n_sims=50_000, use_dixon_coles=False)
    print(f"{cutoff_str[:4]} final: {team_a} {r['trophy_a']:.1%} vs {team_b} {r['trophy_b']:.1%}"
          f"  (lambdas {la:.2f}/{lb:.2f})  — actual: {actual_summary}")


def run_historical_finals_backtest(df_all):
    print("=== Historical finals backtest (sanity check, n=4) ===")
    backtest_final(df_all, "Argentina", "France", "2018-07-14", "France won 4-2")
    backtest_final(df_all, "Germany", "Argentina", "2014-07-12", "Germany won 1-0 AET")
    backtest_final(df_all, "Spain", "Netherlands", "2010-07-10", "Spain won 1-0 AET")
    backtest_final(df_all, "Argentina", "France", "2022-12-17", "3-3 AET, Argentina won on penalties", penalty_edge=0.566)


def run_large_scale_backtest(df_all):
    print("\n=== Large-scale out-of-sample backtest (real validation) ===")
    cutoff = pd.Timestamp("2023-01-01")
    panel = build_panel(df_all, cutoff)
    strengths, home_adv = fit_team_strengths(panel)

    test = df_all[(df_all.date >= cutoff) & (df_all.date < "2026-01-01") & df_all.home_score.notna()].copy()
    test = test[test.home_team.isin(strengths.index) & test.away_team.isin(strengths.index)]

    def match_probs(home_team, away_team, neutral, max_g=10):
        la = strengths.loc[home_team, "attack"] * strengths.loc[away_team, "defense"] * (1 if neutral else home_adv)
        lb = strengths.loc[away_team, "attack"] * strengths.loc[home_team, "defense"]
        ga = np.arange(max_g + 1)
        pa, pb = poisson.pmf(ga, la), poisson.pmf(ga, lb)
        joint = np.outer(pa, pb)
        return np.tril(joint, -1).sum(), np.trace(joint), np.triu(joint, 1).sum()

    briers, correct, n = [], 0, 0
    for _, r in test.iterrows():
        ph, pdraw, pa = match_probs(r.home_team, r.away_team, r.neutral)
        actual = "home" if r.home_score > r.away_score else ("draw" if r.home_score == r.away_score else "away")
        outcome_vec = np.array([actual == "home", actual == "draw", actual == "away"], dtype=float)
        pred_vec = np.array([ph, pdraw, pa])
        briers.append(np.sum((pred_vec - outcome_vec) ** 2))
        correct += (["home", "draw", "away"][np.argmax(pred_vec)] == actual)
        n += 1

    outcomes = np.where(test.home_score > test.away_score, "home",
                         np.where(test.home_score == test.away_score, "draw", "away"))
    base = pd.Series(outcomes).value_counts(normalize=True)
    base_vec = np.array([base.get(o, 0) for o in ["home", "draw", "away"]])
    naive_briers = [np.sum((base_vec - np.array([o == "home", o == "draw", o == "away"], dtype=float)) ** 2)
                     for o in outcomes]

    print(f"N={n} matches (2023-2026)")
    print(f"Model Brier score: {np.mean(briers):.3f}  |  Accuracy: {correct/n:.1%}")
    print(f"Naive baseline Brier score: {np.mean(naive_briers):.3f}")


if __name__ == "__main__":
    df_all = pd.read_csv("data/results.csv", parse_dates=["date"])
    run_historical_finals_backtest(df_all)
    run_large_scale_backtest(df_all)
