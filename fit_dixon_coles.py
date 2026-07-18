"""
Fits the Dixon-Coles rho parameter (low-score correlation correction) via
maximum likelihood on a sample of historical matches. Run this to reproduce
the DIXON_COLES_RHO constant hardcoded in model.py.

Run: python fit_dixon_coles.py
"""
import pandas as pd
import numpy as np
from scipy.stats import poisson
from scipy.optimize import minimize_scalar
from model import fit_team_strengths


def tau(x, y, lam_h, lam_a, rho):
    if x == 0 and y == 0: return 1 - lam_h * lam_a * rho
    if x == 0 and y == 1: return 1 + lam_h * rho
    if x == 1 and y == 0: return 1 + lam_a * rho
    if x == 1 and y == 1: return 1 - rho
    return 1.0


def main():
    panel = pd.read_csv("data/panel.csv", parse_dates=["date"])
    strengths, home_adv = fit_team_strengths(panel)

    df = pd.read_csv("data/results.csv", parse_dates=["date"])
    df = df[df.home_score.notna()].copy()
    df = df[df.home_team.isin(strengths.index) & df.away_team.isin(strengths.index)]
    df["home_score"] = df.home_score.astype(int)
    df["away_score"] = df.away_score.astype(int)
    sample = df.sample(n=15_000, random_state=1)

    def neg_log_lik(rho):
        ll = 0.0
        for _, r in sample.iterrows():
            lam_h = strengths.loc[r.home_team, "attack"] * strengths.loc[r.away_team, "defense"] * (1 if r.neutral else home_adv)
            lam_a = strengths.loc[r.away_team, "attack"] * strengths.loc[r.home_team, "defense"]
            t = max(tau(min(r.home_score, 1), min(r.away_score, 1), lam_h, lam_a, rho), 1e-6)
            ll += np.log(t) + poisson.logpmf(r.home_score, lam_h) + poisson.logpmf(r.away_score, lam_a)
        return -ll

    res = minimize_scalar(neg_log_lik, bounds=(-0.15, 0.15), method="bounded")
    print(f"Fitted Dixon-Coles rho: {res.x:.4f}")
    print("(published literature range for this parameter is roughly -0.1 to -0.2)")


if __name__ == "__main__":
    main()
