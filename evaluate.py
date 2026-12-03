"""
evaluate.py -- nested, forward-chaining evaluation of World Cup knockout forecasts.

For every test World Cup (1986-2026) the ENTIRE model-development pipeline
(feature-set selection by inner cross-validation, then coefficient estimation)
is re-run using only tournament editions that had finished before the test
World Cup's knockout stage began. Nothing from the test tournament's knockout
stage, or from any later tournament, touches model development.

Forecasts are made once, at the end of the group stage, and are frozen for the
whole knockout stage (no within-knockout updating).
"""
import sys, os, math, json, pickle, itertools
import numpy as np
import pandas as pd
from scipy.optimize import minimize

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
V1_DIR = sys.argv[2] if len(sys.argv) > 2 else None   # path to original repo (optional)
LN10 = math.log(10)
HOME_ADV = 100.0
RIDGE = float(os.environ.get("RIDGE", "0.5"))  # fixed a priori; L2 penalty on non-Elo coefficients
EPS = 1e-12

ed = pd.read_pickle(os.path.join(OUT, "editions.pkl"))
tf = pd.read_pickle(os.path.join(OUT, "team_feats.pkl"))
ko = pd.read_pickle(os.path.join(OUT, "ko_matches.pkl"))
tf["gd"] = (tf.gf - tf.ga) / tf.n_grp
tf["d_elo_s"] = tf.d_elo / 400.0 * LN10
F = {(r.eid, r.team): r for r in tf.itertuples()}
ED = {r.eid: r for r in ed.itertuples()}

# hosts = teams that played at least one non-neutral match at home in the edition
HOSTS = {}
for eid, g in ko.groupby("eid"):
    HOSTS[eid] = set(g[~g.neutral].home)
mel = pd.read_pickle(os.path.join(OUT, "matches_elo.pkl"))
for r in ed.itertuples():
    g = mel[(mel.tournament == r.tournament) & (mel.date >= r.start) & (mel.date <= r.end)]
    HOSTS[r.eid] = set(g[~g.neutral].home_team)

CANDIDATES = {
    "Elo": [],
    "Elo+dElo": ["d_elo_s"],
    "Elo+GD": ["gd"],
    "Elo+Att": ["att"],
    "Elo+Def": ["dfn"],
    "Elo+Att+Def": ["att", "dfn"],
    "Elo+Att+Def+dElo": ["att", "dfn", "d_elo_s"],
}


def x_elo(eid, a, b, home_a):
    """Pre-tournament Elo difference in logit units (eloratings.net scale)."""
    fa, fb = F[(eid, a)], F[(eid, b)]
    return (fa.elo_pre - fb.elo_pre + HOME_ADV * home_a) / 400.0 * LN10


def design(rows, feats):
    X, y = [], []
    for r in rows.itertuples():
        home_a = 0.0 if r.neutral else 1.0      # schedule-based venue, known in advance
        fa, fb = F[(r.eid, r.home)], F[(r.eid, r.away)]
        X.append([x_elo(r.eid, r.home, r.away, home_a)] +
                 [getattr(fa, k) - getattr(fb, k) for k in feats])
        y.append(1.0 if r.adv == r.home else 0.0)
    return np.array(X), np.array(y)


def fit(X, y):
    """Logistic regression with no intercept (forecasts are orientation-free)."""
    k = X.shape[1]

    def nll(c):
        z = X @ c
        pen = RIDGE * np.sum(c[1:] ** 2)
        return np.sum(np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y)) + pen

    def grad(c):
        p = 1 / (1 + np.exp(-(X @ c)))
        g = X.T @ (p - y)
        g[1:] += 2 * RIDGE * c[1:]
        return g
    c0 = np.zeros(k); c0[0] = 1.0
    return minimize(nll, c0, jac=grad, method="BFGS").x


def predict(X, c):
    return 1 / (1 + np.exp(-(X @ c)))


def logloss(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def select_and_fit(train_eids):
    """Inner leave-one-edition-out CV over training editions to choose the
    feature set, then refit chosen set on all training data."""
    tr = ko[ko.eid.isin(train_eids)]
    scores = {}
    for name, feats in CANDIDATES.items():
        X, y = design(tr, feats)
        eids = tr.eid.values
        ll = np.empty(len(y))
        for e in np.unique(eids):
            m = eids == e
            c = fit(X[~m], y[~m])
            ll[m] = logloss(predict(X[m], c), y[m])
        scores[name] = ll.mean()
    best = min(scores, key=scores.get)
    X, y = design(tr, CANDIDATES[best])
    return best, fit(X, y), scores


def pair_prob(eid, a, b, model):
    """P(a eliminates b) for a hypothetical matchup at the end of the group stage."""
    kind = model[0]
    ha = (a in HOSTS[eid]) - (b in HOSTS[eid])
    if kind == "coin":
        return 0.5
    if kind == "elo_pre":
        return 1 / (1 + 10 ** (-(F[(eid, a)].elo_pre - F[(eid, b)].elo_pre + HOME_ADV * ha) / 400))
    if kind == "elo_ko":
        return 1 / (1 + 10 ** (-(F[(eid, a)].elo_ko - F[(eid, b)].elo_ko + HOME_ADV * ha) / 400))
    if kind == "fitted":
        feats, c = model[1], model[2]
        fa, fb = F[(eid, a)], F[(eid, b)]
        x = np.array([x_elo(eid, a, b, ha)] + [getattr(fa, k) - getattr(fb, k) for k in feats])
        return float(1 / (1 + np.exp(-(x @ c))))
    if kind == "v1":
        return model[1](eid, a, b)
    raise ValueError(kind)


def match_probs(rows, model):
    out = []
    for r in rows.itertuples():
        if model[0] in ("elo_pre", "elo_ko", "coin", "v1"):
            ha = 0.0 if r.neutral else 1.0
            if model[0] == "coin":
                p = 0.5
            elif model[0] == "v1":
                p = model[1](r.eid, r.home, r.away)
            else:
                col = "elo_pre" if model[0] == "elo_pre" else "elo_ko"
                d = getattr(F[(r.eid, r.home)], col) - getattr(F[(r.eid, r.away)], col) + HOME_ADV * ha
                p = 1 / (1 + 10 ** (-d / 400))
        else:
            X, _ = design(rows.loc[[r.Index]], model[1])
            p = float(predict(X, model[2])[0])
        out.append(p)
    return np.array(out)


def champion_probs(eid, model):
    """Exact bracket recursion (the limit of infinitely many Monte Carlo runs)."""
    tree = ED[eid].bracket
    cache = {}

    def P(a, b):
        if (a, b) not in cache:
            cache[(a, b)] = pair_prob(eid, a, b, model)
            cache[(b, a)] = 1 - cache[(a, b)]
        return cache[(a, b)]

    def win(node):
        if isinstance(node, str):
            return {node: 1.0}
        L, R = win(node[0]), win(node[1])
        out = {}
        for a, pa in L.items():
            out[a] = pa * sum(pb * P(a, b) for b, pb in R.items())
        for b, pb in R.items():
            out[b] = pb * sum(pa * P(b, a) for a, pa in L.items())
        return out
    return win(tree)


# ---------------------------------------------------------------------------
# Original (v1) specification, re-implemented exactly from worldcup_model.py
# ---------------------------------------------------------------------------
V1_NAME = {"USA": "United States", "Korea Republic": "South Korea", "Ireland": "Republic of Ireland",
           "West Germany": "Germany", "USSR": "Russia", "Cabo Verde": "Cape Verde",
           "Yugoslavia": None}


def load_v1():
    if not V1_DIR:
        return None
    sys.path.insert(0, V1_DIR)
    import worldcup_model as wm
    import backtests as bt
    from scipy.stats import poisson as pois
    ratings = {}
    sets = [(bt.TOURNAMENTS_MODERN, True), (bt.TOURNAMENTS_LEGACY, False),
            ({"2026": ("Spain", wm.TEAMS_2026, wm.BRACKET_2026)}, True)]
    for tours, pri in sets:
        for y, (_, teams, _) in tours.items():
            pts = wm.build_ratings(teams, wm.WEIGHTS, pri)
            eid = f"FIFA World Cup {y}"
            mapped = {}
            for t, v in pts.items():
                n = V1_NAME.get(t, t)
                if t == "Yugoslavia":
                    n = "Yugoslavia" if y == "1990" else "Serbia"
                mapped[n] = v
            ratings[eid] = mapped
    e = wm.ENGINE
    k = np.arange(0, 25)

    def p_beat(eid, a, b):
        pts = ratings[eid]
        diff = (pts[a] - pts[b]) / e["divisor"]
        la = min(e["lam_max"], max(e["lam_min"], e["base_lambda"] * math.exp(e["amp"] * math.tanh(diff))))
        lb = min(e["lam_max"], max(e["lam_min"], e["base_lambda"] * math.exp(-e["amp"] * math.tanh(diff))))

        def wdl(x, y):
            pa, pb = pois.pmf(k, x), pois.pmf(k, y)
            M = np.outer(pa, pb)
            return np.tril(M, -1).sum(), np.trace(M)
        w90, d90 = wdl(la, lb)
        wet, det = wdl(la * e["et_factor"], lb * e["et_factor"])
        return w90 + d90 * (wet + det * 0.5)
    return ratings, p_beat


def main():
    wcs = ed[(ed.tournament == "FIFA World Cup") & (ed.year >= 1986)].sort_values("start")
    v1 = load_v1()
    rows_all, champ_rows, sel_log = [], [], []
    for w in wcs.itertuples():
        train = ed[(ed.end < w.ko_start) & (ed.eid != w.eid)].eid.tolist()
        best, coef, scores = select_and_fit(train)
        # robustness: WC-only training history (prior World Cups only)
        train_wc = ed[(ed.end < w.ko_start) & (ed.tournament == "FIFA World Cup")].eid.tolist()
        Xw, yw = design(ko[ko.eid.isin(train_wc)], [])
        coef_wc = fit(Xw, yw)
        # robustness: fixed full hybrid (all group-stage features) always used
        Xf, yf = design(ko[ko.eid.isin(train)], CANDIDATES["Elo+Att+Def+dElo"])
        coef_full = fit(Xf, yf)
        sel_log.append(dict(test=w.eid, n_train_editions=len(train),
                            n_train_matches=int(ko.eid.isin(train).sum()), selected=best,
                            coef=[round(float(c), 3) for c in coef],
                            full_coef=[round(float(c), 3) for c in coef_full],
                            cv=dict((k, round(v, 4)) for k, v in scores.items())))
        models = {
            "Coin flip": ("coin",),
            "Elo (pre-tournament)": ("elo_pre",),
            "Elo (through group stage)": ("elo_ko",),
            "Nested hybrid (selected)": ("fitted", CANDIDATES[best], coef),
            "Hybrid, all group features": ("fitted", CANDIDATES["Elo+Att+Def+dElo"], coef_full),
            "Recalibrated Elo (WC-only)": ("fitted", [], coef_wc),
        }
        if v1 and w.eid in v1[0]:
            models["Original v1 (hand-coded inputs)"] = ("v1", v1[1])
        test = ko[ko.eid == w.eid]
        y = (test.adv == test.home).astype(float).values
        for name, mdl in models.items():
            p = match_probs(test, mdl)
            for pi, yi, r in zip(p, y, test.itertuples()):
                rows_all.append(dict(wc=w.year, model=name, home=r.home, away=r.away, p=pi, y=yi,
                                     ll=float(logloss(np.array([pi]), np.array([yi]))[0]),
                                     brier=(pi - yi) ** 2))
            cp = champion_probs(w.eid, mdl)
            ranked = sorted(cp.items(), key=lambda t: -t[1])
            rank = [t for t, _ in ranked].index(w.champion) + 1
            champ_rows.append(dict(wc=w.year, model=name, champion=w.champion,
                                   p_champ=cp[w.champion], rank=rank,
                                   top3=[(t, round(p, 3)) for t, p in ranked[:3]]))
        print(f"{w.eid}: train editions={len(train)}, selected={best}, coef={np.round(coef,3)}")
    M = pd.DataFrame(rows_all)
    C = pd.DataFrame(champ_rows)
    M.to_csv(os.path.join(OUT, "match_forecasts.csv"), index=False)
    C.to_csv(os.path.join(OUT, "champion_forecasts.csv"), index=False)
    json.dump(sel_log, open(os.path.join(OUT, "selection_log.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
