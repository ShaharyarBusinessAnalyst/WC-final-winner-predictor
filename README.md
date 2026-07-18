# Argentina vs Spain — World Cup Final Predictor

Poisson attack/defense model + Monte Carlo simulation for the 2026 FIFA
World Cup Final, with a recent-form xG overlay and a Dixon-Coles
correlation correction.

**Result: Spain 52.0% / Argentina 48.0%** to lift the trophy.

## Approach

Only ~23 World Cup finals have ever been played — not enough to train a
classifier on match outcomes. Every national team has hundreds of
individual matches with goal data, though, so the standard approach
(used by Opta, FiveThirtyEight-style models) is to estimate each team's
attack and defense strength from all their matches, then simulate the
specific matchup thousands of times.

## Pipeline

1. **Data**: 49,510 international matches (1872-2026) from
   [martj42/international_results](https://github.com/martj42/international_results),
   reshaped into a team-perspective panel with two weights per match:
   tournament tier (World Cup=60 ... friendly=20) and exponential
   recency decay (2-year half-life).
2. **Core model** (`model.py: fit_team_strengths`): weighted Poisson GLM,
   `log(goals) = attack[team] + defense[opponent] + home_adv * is_home`,
   fit across all 336 teams via sparse one-hot encoding + sklearn's
   `PoissonRegressor`.
3. **Recent-form overlay**: shot-level xG from
   [StatsBomb's open data](https://github.com/statsbomb/open-data)
   (2018 WC, 2022 WC, Copa America 2024, Euro 2020/2024), opponent-adjusted
   against the 2026 World Cup peer group, blended 70/30 with the core model.
4. **Player-legacy multiplier**: point-scored comparison across each
   squad's starting XI (Ballon d'Ors, WC/CL/continental titles, an
   age-adjusted potential bonus for young players), combined with squad
   market value (Transfermarkt). Excludes current-tournament form, since
   that's already inside step 3.
5. **Dixon-Coles correction** (rho = -0.1256, `fit_dixon_coles.py`):
   adjusts the joint score probability for the real-world correlation in
   low-scoring games.
6. **Monte Carlo simulation** (`model.py: simulate_final`): 100,000
   trials, resolved through extra time then penalties, using each team's
   real historical shootout win rate (`shootouts.csv`) rather than a
   coin-flip.

## Validation (`backtest.py`)

- 4 historical finals (2010, 2014, 2018, 2022): model favored the actual
  winner all 4 times, with confidence tracking how close each game was.
- Out-of-sample: fit on pre-2023 data, scored against 3,280 real matches
  from 2023-2026. Brier score 0.509 vs. 0.636 for a naive baseline.

## Limitations

- Player-legacy scoring weights are a designed point system, not fit
  from outcome data.
- Uses predicted starting XIs, not confirmed lineups.
- No fatigue/rest-days term.
- Copa America 2019/2021 have real xG data gaps.

## Running it

```bash
pip install -r requirements.txt
python data_prep.py            # builds data/panel.csv
python fetch_statsbomb_data.py # downloads StatsBomb open-data (122MB, not committed)
python compute_xg.py           # builds the xG/corners/possession CSVs
python fit_dixon_coles.py      # reproduces the rho constant in model.py
python backtest.py             # runs both backtests
python model.py                # runs the final prediction
```

## Files

- `data_prep.py` — builds `data/panel.csv` from raw results
- `model.py` — core pipeline: `fit_team_strengths`, `expected_goals`,
  `blend_with_recent_form`, `apply_player_legacy`, `simulate_final`
- `compute_xg.py` — xG/corners/possession/defense stats from StatsBomb events
- `fit_dixon_coles.py`, `backtest.py` — validation scripts
- `fetch_statsbomb_data.py` — downloads raw StatsBomb data (not committed)
- `data/` — processed CSVs plus context notes (`summary.md`,
  `xg_context.md`, `key_players.md`)

Data: [martj42/international_results](https://github.com/martj42/international_results)
(match results), [StatsBomb open-data](https://github.com/statsbomb/open-data)
(event data, used under their Public Data User Agreement).
