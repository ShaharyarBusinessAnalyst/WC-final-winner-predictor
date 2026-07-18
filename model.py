"""Poisson attack/defense model for Argentina vs Spain, WC 2026 final."""
import pandas as pd
import numpy as np


def fit_team_strengths(panel: pd.DataFrame):
    """log(goals) = attack[team] + defense[opponent] + home_adv*is_home, weighted Poisson GLM."""
    from sklearn.linear_model import PoissonRegressor
    from sklearn.preprocessing import OneHotEncoder
    import scipy.sparse as sp

    teams = sorted(panel["team"].unique())
    enc_team = OneHotEncoder(categories=[teams], drop="first", sparse_output=True)
    enc_opp = OneHotEncoder(categories=[teams], drop="first", sparse_output=True)
    X_team = enc_team.fit_transform(panel[["team"]])
    X_opp = enc_opp.fit_transform(panel[["opponent"]])
    X_home = sp.csr_matrix(panel[["is_home"]].astype(float).values)
    X = sp.hstack([X_team, X_opp, X_home]).tocsr()

    model = PoissonRegressor(alpha=1e-4, max_iter=500)
    model.fit(X, panel["goals_for"], sample_weight=panel["weight"])

    n = len(teams) - 1
    attack_coef = dict(zip(teams[1:], model.coef_[:n]))
    defense_coef = dict(zip(teams[1:], model.coef_[n:2*n]))
    attack_coef[teams[0]] = 0.0
    defense_coef[teams[0]] = 0.0
    home_adv = float(np.exp(model.coef_[-1]))

    strengths = pd.DataFrame({
        "attack": {t: np.exp(attack_coef[t]) for t in teams},
        "defense": {t: np.exp(defense_coef[t]) for t in teams},
    })
    return strengths, home_adv


def expected_goals(strengths: pd.DataFrame, home_advantage: float,
                    team_a: str, team_b: str, neutral: bool = True):
    lambda_a = strengths.loc[team_a, "attack"] * strengths.loc[team_b, "defense"]
    lambda_b = strengths.loc[team_b, "attack"] * strengths.loc[team_a, "defense"]
    if not neutral:
        lambda_a *= home_advantage
    return lambda_a, lambda_b


def opponent_adjusted_recent_rate(strengths: pd.DataFrame, team: str) -> float:
    # per-match ratio (xG / opponent defense) blows up with a small elite-only
    # sample, so adjust the average rate by average opponent strength instead
    df = pd.read_csv("data/statsbomb_xg_matches.csv")
    xg_total, opp_defenses = 0.0, []
    for _, r in df.iterrows():
        if r.home_team == team:
            opp, xg = r.away_team, r.home_xg
        elif r.away_team == team:
            opp, xg = r.home_team, r.away_xg
        else:
            continue
        xg_total += xg
        if opp in strengths.index:
            opp_defenses.append(strengths.loc[opp, "defense"])
    if not opp_defenses:
        return 1.8
    flat_rate = xg_total / len(opp_defenses)
    import json
    peer_group = json.load(open("data/wc2026_teams.json"))
    peer_group_defense = strengths.loc[strengths.index.isin(peer_group), "defense"].mean()
    mean_opp_defense_faced = np.mean(opp_defenses)
    return flat_rate * (mean_opp_defense_faced / peer_group_defense)

BLEND_WEIGHT_RECENT = 0.3

def blend_with_recent_form(lambda_core: float, team: str, strengths: pd.DataFrame) -> float:
    recent_rate = opponent_adjusted_recent_rate(strengths, team)
    return (1 - BLEND_WEIGHT_RECENT) * lambda_core + BLEND_WEIGHT_RECENT * recent_rate


# honors points: 3/Ballon d'Or, 3/WC title, 2/CL title, 1/continental title, +potential bonus
ARGENTINA_XI_HONORS = {
    "Messi": (8, 1, 4, 2, 0),
    "E. Martinez": (0, 1, 0, 2, 0),
    "Romero": (0, 1, 0, 2, 0), "Molina": (0, 1, 0, 2, 0),
    "Tagliafico": (0, 1, 0, 2, 0), "L. Martinez": (0, 1, 0, 2, 0),
    "Mac Allister": (0, 1, 0, 2, 0), "E. Fernandez": (0, 1, 0, 2, 0),
    "Paredes": (0, 1, 0, 2, 0), "De Paul": (0, 1, 0, 2, 0),
    "Alvarez": (0, 1, 0, 2, 0),
}
SPAIN_XI_HONORS = {
    "Rodri": (1, 0, 2, 1, 0), "Carvajal": (0, 0, 5, 1, 0),
    "Yamal": (0, 0, 0, 1, 3), "Pedri": (0, 0, 0, 1, 0),
    "Cucurella": (0, 0, 0, 1, 0), "Oyarzabal": (0, 0, 0, 1, 0),
    "Simon": (0, 0, 0, 1, 0), "Laporte": (0, 0, 0, 1, 0),
    "Le Normand": (0, 0, 0, 1, 0), "Merino": (0, 0, 0, 1, 0),
    "Williams": (0, 0, 0, 1, 0),
}

def legacy_score(honors: dict) -> float:
    return sum(3*bd + 3*wc + 2*cl + 1*cont + pot for bd, wc, cl, cont, pot in honors.values())

# Squad market value (Transfermarkt, 2026 WC squads, EUR millions) — a real
# lineup-quality signal, independent of trophy pedigree. Notably pulls the
# OTHER direction from the honors score: Spain's squad is priced higher by
# the market even though Argentina's XI has more collective trophy pedigree.
SQUAD_MARKET_VALUE = {"Argentina": 807.5, "Spain": 1220.0}

def compute_legacy_multiplier(k_honors: float = 0.08, k_market: float = 0.08):
    s_arg, s_spa = legacy_score(ARGENTINA_XI_HONORS), legacy_score(SPAIN_XI_HONORS)
    honors_diff = (s_arg - s_spa) / (s_arg + s_spa)

    v_arg, v_spa = SQUAD_MARKET_VALUE["Argentina"], SQUAD_MARKET_VALUE["Spain"]
    market_diff = (v_arg - v_spa) / (v_arg + v_spa)  # negative here (Spain's squad worth more)

    mult_honors = {"Argentina": 1 + k_honors*max(honors_diff,0), "Spain": 1 + k_honors*max(-honors_diff,0)}
    mult_market = {"Argentina": 1 + k_market*max(market_diff,0), "Spain": 1 + k_market*max(-market_diff,0)}
    return {t: mult_honors[t] * mult_market[t] for t in ("Argentina", "Spain")}

LEGACY_MULTIPLIER = compute_legacy_multiplier()

def apply_player_legacy(lambda_val: float, team: str) -> float:
    return lambda_val * LEGACY_MULTIPLIER.get(team, 1.0)


# shootouts.csv: Argentina 15/23 (65%), Spain 7/14 (50%)
SHOOTOUT_WINRATE = {"Argentina": 15/23, "Spain": 7/14}
def shootout_edge(team_a: str, team_b: str) -> float:
    wa, wb = SHOOTOUT_WINRATE.get(team_a, 0.5), SHOOTOUT_WINRATE.get(team_b, 0.5)
    return wa / (wa + wb) if (wa + wb) > 0 else 0.5


DIXON_COLES_RHO = -0.1256  # fit_dixon_coles.py

def dixon_coles_tau(x, y, lam_a, lam_b, rho=DIXON_COLES_RHO):
    if x == 0 and y == 0: return 1 - lam_a * lam_b * rho
    if x == 0 and y == 1: return 1 + lam_a * rho
    if x == 1 and y == 0: return 1 + lam_b * rho
    if x == 1 and y == 1: return 1 - rho
    return 1.0

def dixon_coles_score_matrix(lambda_a: float, lambda_b: float, max_g: int = 10):
    from scipy.stats import poisson
    ga = np.arange(max_g + 1)
    pa = poisson.pmf(ga, lambda_a); pb = poisson.pmf(ga, lambda_a * 0 + lambda_b)
    joint = np.outer(pa, pb)
    for x in range(2):
        for y in range(2):
            joint[x, y] *= dixon_coles_tau(x, y, lambda_a, lambda_b)
    joint /= joint.sum()
    return joint


def simulate_final(lambda_a: float, lambda_b: float, n_sims: int = 100_000,
                    seed: int = 42, penalty_edge_a: float = 0.5, use_dixon_coles: bool = True):
    rng = np.random.default_rng(seed)

    if use_dixon_coles:
        joint = dixon_coles_score_matrix(lambda_a, lambda_b)
        flat = joint.flatten()
        idx = rng.choice(len(flat), size=n_sims, p=flat)
        max_g = joint.shape[0]
        goals_a = idx // max_g
        goals_b = idx % max_g
        score_matrix = joint[:7, :7]
    else:
        goals_a = rng.poisson(lambda_a, n_sims)
        goals_b = rng.poisson(lambda_b, n_sims)
        max_g = 6
        score_matrix = np.zeros((max_g + 1, max_g + 1))
        for i in range(max_g + 1):
            for j in range(max_g + 1):
                score_matrix[i, j] = ((goals_a == i) & (goals_b == j)).mean()

    reg_win_a = (goals_a > goals_b).mean()
    reg_win_b = (goals_a < goals_b).mean()
    reg_draw = (goals_a == goals_b).mean()

    drawn = goals_a == goals_b
    n_drawn = drawn.sum()
    et_a = rng.poisson(lambda_a / 3, n_drawn)
    et_b = rng.poisson(lambda_b / 3, n_drawn)
    et_win_a = (et_a > et_b).sum()
    et_win_b = (et_a < et_b).sum()
    still_drawn = (et_a == et_b).sum()

    pens = rng.random(still_drawn) < penalty_edge_a
    pen_win_a = pens.sum()
    pen_win_b = still_drawn - pen_win_a

    trophy_a = (reg_win_a * n_sims + et_win_a + pen_win_a) / n_sims
    trophy_b = (reg_win_b * n_sims + et_win_b + pen_win_b) / n_sims

    return {
        "reg_win_a": reg_win_a, "reg_draw": reg_draw, "reg_win_b": reg_win_b,
        "et_win_a": et_win_a / n_sims, "et_win_b": et_win_b / n_sims,
        "pen_win_a": pen_win_a / n_sims, "pen_win_b": pen_win_b / n_sims,
        "trophy_a": trophy_a, "trophy_b": trophy_b,
        "score_matrix": score_matrix,
    }


if __name__ == "__main__":
    panel = pd.read_csv("data/panel.csv", parse_dates=["date"])
    strengths, home_adv = fit_team_strengths(panel)

    la_core, ls_core = expected_goals(strengths, home_adv, "Argentina", "Spain", neutral=True)
    la = apply_player_legacy(blend_with_recent_form(la_core, "Argentina", strengths), "Argentina")
    ls = apply_player_legacy(blend_with_recent_form(ls_core, "Spain", strengths), "Spain")
    edge = shootout_edge("Argentina", "Spain")

    result = simulate_final(la, ls, penalty_edge_a=edge)
    print(f"Expected goals — Argentina: {la:.2f}, Spain: {ls:.2f}")
    print(f"Trophy — Argentina: {result['trophy_a']:.1%}, Spain: {result['trophy_b']:.1%}")
