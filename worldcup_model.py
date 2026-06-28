"""
worldcup_model.py
=================
Hybrid Prior-Performance Monte Carlo model for forecasting FIFA World Cup
knockout outcomes.

Companion code for:
  Fabio Ricardo Araujo da Silva, "A Hybrid Prior-Performance Monte Carlo Model
  for Forecasting FIFA World Cup Knockout Outcomes: Methodology and Retrospective
  Validation 1986-2026."

The model assigns each team a scalar strength rating from a weighted blend of
season-long priors (FIFA ranking, squad market value), group-stage performance
(expected goals created/conceded, goals, individual 'star' output), and a
pre-tournament goalkeeper/defensive-pedigree term. Rating differences drive a
Poisson goal-scoring engine with extra-time and penalty-shootout resolution, and
the fixed knockout bracket is simulated many times to estimate each team's
championship probability.

NO knockout-stage result is ever used as a model input. Knockout matches are
simulated from frozen pre-knockout ratings.

Usage:
    python worldcup_model.py            # 2026 prediction
    python worldcup_model.py --sims 300000
    python backtests.py                 # reproduce 1986-2022 validation

License: MIT (see LICENSE). Data sources documented in README.md.
"""

import argparse
import math
import random
import statistics as st
from collections import defaultdict

# ----------------------------------------------------------------------
# Final weight configuration (see paper, Section 3).
# (w_xg, w_goals, w_star, w_value, w_rank, w_def, xga_share, w_gk)
# ----------------------------------------------------------------------
WEIGHTS = dict(
    w_xg=0.13,      # group-stage xG created
    w_goals=0.05,   # group-stage goals scored
    w_star=0.03,    # best player's group goals + assists
    w_value=0.20,   # aggregate squad market value (log)
    w_rank=0.70,    # pre-tournament FIFA ranking
    w_def=0.55,     # defensive leakiness penalty (on xG conceded)
    xga_share=1.0,  # fraction of defensive term from xGA vs raw GA
    w_gk=0.35,      # goalkeeper / defensive-pedigree bonus
)

ENGINE = dict(
    base_lambda=1.35,   # baseline expected goals per side
    amp=0.5,            # tanh amplitude on rating difference
    divisor=400.0,      # rating-difference scale
    et_factor=0.33,     # extra-time scoring rate multiplier
    lam_min=0.25,
    lam_max=3.5,
    points_base=1500.0,
    points_spread=250.0,
)


def zscore(d):
    """Standardize a dict of values to z-scores."""
    vals = list(d.values())
    mean = st.mean(vals)
    sd = st.pstdev(vals) or 1.0
    return {k: (v - mean) / sd for k, v in d.items()}


def poisson(lam, rng):
    """Knuth Poisson sampler."""
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while True:
        k += 1
        p *= rng.random()
        if p <= L:
            return k - 1


def build_ratings(teams, weights, has_priors=True):
    """
    Build scalar strength ratings from per-team feature dict.

    Each team in `teams` maps to a tuple:
        (xGF, xGA, GF, GA, star, value_m, rank_pos, gk_pedigree)
    where value_m and rank_pos are ignored when has_priors=False
    (pre-1994 era), in which case a single 'pedigree' rating supplied
    in place of rank_pos carries the combined prior weight.
    """
    names = list(teams.keys())
    xgf = zscore({t: teams[t][0] / 3.0 for t in names})
    xga = zscore({t: teams[t][1] / 3.0 for t in names})
    gf = zscore({t: teams[t][2] / 3.0 for t in names})
    ga = zscore({t: teams[t][3] / 3.0 for t in names})
    star = zscore({t: teams[t][4] for t in names})
    gk = zscore({t: teams[t][7] for t in names})
    w = weights

    if has_priors:
        rank = zscore({t: -teams[t][6] for t in names})
        has_value = all(teams[t][5] > 0 for t in names)
        if has_value:
            value = zscore({t: math.log(teams[t][5]) for t in names})
            rank_w, value_w = w["w_rank"], w["w_value"]
        else:
            # ranking exists but squad-value data does not (pre ~2008):
            # fold the value weight into ranking, keep all other terms identical.
            value = {t: 0.0 for t in names}
            rank_w, value_w = w["w_rank"] + w["w_value"], 0.0
        att = {t: (rank_w * rank[t] + value_w * value[t]
                   + w["w_xg"] * xgf[t] + w["w_goals"] * gf[t]
                   + w["w_star"] * star[t]) for t in names}
    else:
        # pre-1994: teams[t][6] holds a 1-10 pedigree rating; it absorbs the
        # combined rank+value weight, preserving the relative perf weighting.
        ped = zscore({t: teams[t][6] for t in names})
        prior_w = w["w_rank"] + w["w_value"]
        perf = w["w_xg"] + w["w_goals"] + w["w_star"]
        f = w["w_value"] / (w["w_xg"] + w["w_goals"] + w["w_star"] + w["w_rank"])
        att = {t: (prior_w * ped[t]
                   + (w["w_xg"] * (1 + f)) * xgf[t]
                   + (w["w_goals"] * (1 + f)) * gf[t]
                   + (w["w_star"] * (1 + f)) * star[t]) for t in names}

    defn = {t: (w["w_def"] * (w["xga_share"] * xga[t]
                             + (1 - w["xga_share"]) * ga[t])
                - w["w_gk"] * gk[t]) for t in names}

    e = ENGINE
    return {t: e["points_base"] + e["points_spread"] * (att[t] - defn[t])
            for t in names}


def play_match(a, b, pts, rng):
    """Simulate one knockout match; return the winner."""
    e = ENGINE
    diff = (pts[a] - pts[b]) / e["divisor"]
    la = min(e["lam_max"], max(e["lam_min"],
             e["base_lambda"] * math.exp(e["amp"] * math.tanh(diff))))
    lb = min(e["lam_max"], max(e["lam_min"],
             e["base_lambda"] * math.exp(-e["amp"] * math.tanh(diff))))
    ga, gb = poisson(la, rng), poisson(lb, rng)
    if ga != gb:
        return a if ga > gb else b
    # extra time
    ea, eb = poisson(la * e["et_factor"], rng), poisson(lb * e["et_factor"], rng)
    if ea != eb:
        return a if ea > eb else b
    # penalty shootout: unbiased coin flip
    return a if rng.random() < 0.5 else b


def simulate(teams, bracket, weights, n_sims=300000, has_priors=True, seed=2026):
    """Run the Monte Carlo bracket simulation; return sorted (team, prob)."""
    pts = build_ratings(teams, weights, has_priors)
    rng = random.Random(seed)
    wins = defaultdict(int)
    for _ in range(n_sims):
        round_teams = [play_match(a, b, pts, rng) for a, b in bracket]
        while len(round_teams) > 1:
            round_teams = [play_match(round_teams[i], round_teams[i + 1], pts, rng)
                           for i in range(0, len(round_teams), 2)]
        wins[round_teams[0]] += 1
    return sorted(((t, c / n_sims) for t, c in wins.items()),
                  key=lambda x: -x[1])


# ----------------------------------------------------------------------
# Example: 2026 World Cup from the Round of 32.
# Feature tuple: (xGF, xGA, GF, GA, star, value_m, rank_pos, gk_pedigree)
# See README.md for full data sourcing.
# ----------------------------------------------------------------------
TEAMS_2026 = {
    "Argentina": (3.9, 1.0, 5, 0, 4, 807, 1, 9),
    "Spain": (6.8, 1.2, 7, 1, 3, 1220, 2, 7),
    "France": (5.6, 2.3, 11, 3, 4, 1520, 3, 7),
    "England": (6.1, 2.4, 6, 2, 3, 1360, 4, 7),
    "Portugal": (3.2, 2.6, 5, 3, 2, 1010, 5, 7),
    "Brazil": (4.3, 2.5, 6, 1, 2, 928, 6, 7),
    "Germany": (7.0, 2.8, 10, 4, 3, 947, 10, 7),
    "Morocco": (3.5, 2.0, 5, 2, 2, 447, 7, 8),
    "Belgium": (4.0, 2.5, 7, 4, 2, 547, 9, 7),
    "Netherlands": (3.1, 2.6, 6, 3, 2, 754, 8, 7),
    "Colombia": (3.2, 2.2, 5, 3, 2, 302, 12, 6),
    "Croatia": (2.4, 3.3, 4, 4, 2, 387, 11, 6),
    "Mexico": (2.4, 1.2, 6, 0, 2, 180, 13, 7),
    "USA": (3.5, 2.2, 7, 5, 3, 385, 15, 6),
    "Senegal": (3.0, 2.0, 7, 2, 2, 478, 14, 7),
    "Switzerland": (5.3, 2.3, 4, 3, 1, 332, 17, 6),
    "Ecuador": (2.7, 1.0, 3, 1, 1, 368, 18, 6),
    "Bosnia and Herzegovina": (1.2, 3.0, 3, 3, 1, 120, 30, 4),
    "Austria": (3.7, 2.0, 6, 4, 2, 250, 19, 5),
    "Algeria": (1.0, 3.5, 4, 4, 1, 256, 20, 4),
    "Cabo Verde": (0.9, 2.6, 2, 2, 1, 40, 31, 3),
    "Ghana": (2.1, 1.8, 4, 4, 1, 230, 26, 4),
    "Paraguay": (1.3, 1.5, 2, 2, 1, 90, 24, 5),
    "Japan": (1.6, 1.9, 5, 3, 1, 270, 16, 5),
    "Sweden": (2.4, 1.6, 4, 4, 1, 406, 25, 5),
    "Norway": (5.5, 2.5, 8, 3, 3, 589, 22, 5),
    "Ivory Coast": (2.6, 2.1, 4, 3, 1, 522, 23, 5),
    "DR Congo": (1.4, 2.5, 3, 3, 1, 90, 29, 4),
    "Egypt": (1.6, 1.8, 3, 3, 2, 120, 27, 6),
    "Australia": (1.2, 2.4, 2, 3, 1, 60, 28, 5),
    "South Africa": (1.5, 2.5, 3, 3, 1, 40, 32, 4),
    "Canada": (4.7, 2.0, 8, 4, 2, 228, 21, 5),
}

BRACKET_2026 = [
    ("Mexico", "Ecuador"), ("USA", "Bosnia and Herzegovina"),
    ("Belgium", "Senegal"), ("Spain", "Austria"),
    ("Switzerland", "Algeria"), ("Argentina", "Cabo Verde"),
    ("Colombia", "Ghana"), ("Germany", "Paraguay"),
    ("Brazil", "Japan"), ("Netherlands", "Morocco"),
    ("France", "Sweden"), ("Ivory Coast", "Norway"),
    ("England", "DR Congo"), ("Portugal", "Croatia"),
    ("Australia", "Egypt"), ("South Africa", "Canada"),
]


def main():
    parser = argparse.ArgumentParser(description="World Cup Monte Carlo model")
    parser.add_argument("--sims", type=int, default=300000,
                        help="number of tournament simulations")
    args = parser.parse_args()

    results = simulate(TEAMS_2026, BRACKET_2026, WEIGHTS,
                       n_sims=args.sims, has_priors=True)
    print(f"\n2026 FIFA World Cup -- championship probabilities "
          f"({args.sims:,} simulations, from Round of 32)\n")
    for i, (team, prob) in enumerate(results, 1):
        if prob < 0.005:
            continue
        marker = " *" if i <= 3 else ""
        print(f"{i:>2}. {team:<22} {100 * prob:5.1f}%{marker}")
    print("\n* = model top-three shortlist")


if __name__ == "__main__":
    main()
