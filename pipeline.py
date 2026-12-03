"""
pipeline.py -- leakage-free data pipeline for the revised World Cup knockout study.

Inputs (public, machine-readable, timestamped):
  results.csv, shootouts.csv  from github.com/martj42/international_results

Outputs (pickled pandas objects in out/):
  matches_elo.pkl   every international match with PRE-match Elo ratings attached
  editions.pkl      one row per validated tournament edition with group/knockout split
  team_feats.pkl    per (edition, team) features computed from information available
                    at the END OF THE GROUP STAGE only
  ko_matches.pkl    every knockout match (excluding 3rd-place) with advancing team

Everything a model sees about a team in edition e is computed from matches dated
strictly before e's first knockout match. Elo hyper-parameters are the published
World Football Elo conventions (eloratings.net) and are never tuned.
"""
import sys, os, math, pickle
import numpy as np
import pandas as pd

DATA = sys.argv[1] if len(sys.argv) > 1 else "../data/international_results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
os.makedirs(OUT, exist_ok=True)

HOME_ADV = 100.0
MAJOR = {"UEFA Euro", "Copa América", "African Cup of Nations", "AFC Asian Cup",
         "Gold Cup", "Confederations Cup", "Oceania Nations Cup", "CONCACAF Championship"}
TRAIN_TOURNAMENTS = {"FIFA World Cup", "UEFA Euro", "Copa América",
                     "African Cup of Nations", "AFC Asian Cup", "Gold Cup",
                     "Confederations Cup"}


def k_factor(t):
    """eloratings.net K by match type (fixed convention, not tuned)."""
    if t == "FIFA World Cup":
        return 60.0
    if t in MAJOR:
        return 50.0
    if "qualification" in t or "Nations League" in t:
        return 40.0
    if t == "Friendly":
        return 20.0
    return 30.0


def gd_mult(gd):
    gd = abs(gd)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11.0 + gd) / 8.0


def run_elo(df):
    """Chronological Elo pass; store pre-match ratings for every match."""
    R = {}
    pre_h, pre_a = np.empty(len(df)), np.empty(len(df))
    for i, r in enumerate(df.itertuples(index=False)):
        rh, ra = R.get(r.home_team, 1500.0), R.get(r.away_team, 1500.0)
        pre_h[i], pre_a[i] = rh, ra
        dr = rh - ra + (0.0 if r.neutral else HOME_ADV)
        we = 1.0 / (10 ** (-dr / 400.0) + 1.0)
        w = 1.0 if r.home_score > r.away_score else (0.5 if r.home_score == r.away_score else 0.0)
        delta = k_factor(r.tournament) * gd_mult(r.home_score - r.away_score) * (w - we)
        R[r.home_team] = rh + delta
        R[r.away_team] = ra - delta
    df = df.copy()
    df["elo_h"], df["elo_a"] = pre_h, pre_a
    return df


def load():
    df = pd.read_csv(os.path.join(DATA, "results.csv"))
    df = df.dropna(subset=["home_score", "away_score"])
    df["date"] = pd.to_datetime(df["date"])
    df["neutral"] = df["neutral"].astype(str).str.upper().eq("TRUE")
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    so = pd.read_csv(os.path.join(DATA, "shootouts.csv"))
    so["date"] = pd.to_datetime(so["date"])
    return df, so


def split_editions(df):
    """Group matches of each major tournament into editions (gap > 60 days => new)."""
    eds = []
    for t in TRAIN_TOURNAMENTS:
        sub = df[df.tournament == t].sort_values("date")
        if sub.empty:
            continue
        gid = (sub.date.diff().dt.days.fillna(0) > 60).cumsum()
        for _, g in sub.groupby(gid):
            eds.append((t, g))
    return eds


def parse_edition(t, g, so):
    """Split an edition into group stage and knockout; validate bracket.
    Returns dict or None if the format can't be validated as groups -> single-elim."""
    g = g.sort_values("date", kind="stable")
    teams = pd.unique(pd.concat([g.home_team, g.away_team]))
    cnt = {x: 0 for x in teams}
    idx_h, idx_a = [], []
    for r in g.itertuples():
        cnt[r.home_team] += 1
        cnt[r.away_team] += 1
        idx_h.append(cnt[r.home_team])
        idx_a.append(cnt[r.away_team])
    g = g.assign(ih=idx_h, ia=idx_a)
    total = pd.Series(cnt)
    m = int(total.min())                       # group matches per team
    if m < 2:
        return None
    grp = g[(g.ih <= m) & (g.ia <= m)]
    ko = g[(g.ih > m) & (g.ia > m)]
    mixed = g[((g.ih <= m) & (g.ia > m)) | ((g.ih > m) & (g.ia <= m))]
    if len(mixed) or len(ko) == 0:
        return None
    if len(grp) * 2 != len(teams) * m:          # every team plays exactly m group games
        return None
    if ko.date.min() < grp.date.max():
        return None
    # determine who advanced in each knockout match
    adv = []
    for r in ko.itertuples():
        if r.home_score != r.away_score:
            adv.append(r.home_team if r.home_score > r.away_score else r.away_team)
            continue
        s = so[(so.date == r.date) & (((so.home_team == r.home_team) & (so.away_team == r.away_team))
                                      | ((so.home_team == r.away_team) & (so.away_team == r.home_team)))]
        if len(s):
            adv.append(s.winner.iloc[0])
            continue
        later = ko[ko.date > r.date]
        inl = [x for x in (r.home_team, r.away_team)
               if ((later.home_team == x) | (later.away_team == x)).any()]
        adv.append(inl[0] if len(inl) == 1 else None)
    ko = ko.assign(adv=adv)
    if ko.adv.isna().any():
        return None
    # drop 3rd-place match: both teams had already lost a knockout match
    losers = set()
    keep = []
    for r in ko.itertuples():
        lose = r.home_team if r.adv == r.away_team else r.away_team
        third = (r.home_team in losers) and (r.away_team in losers)
        keep.append(not third)
        losers.add(lose)
    ko = ko[keep]
    n_ko_teams = len(pd.unique(pd.concat([ko.home_team, ko.away_team])))
    if n_ko_teams < 4 or (n_ko_teams & (n_ko_teams - 1)) or len(ko) != n_ko_teams - 1:
        return None
    # each team loses at most once and champion never loses
    lost = ko.apply(lambda r: r.home_team if r.adv == r.away_team else r.away_team, axis=1)
    if lost.duplicated().any():
        return None
    bracket = build_bracket(ko)
    if bracket is None:
        return None
    return dict(tournament=t, start=g.date.min(), ko_start=ko.date.min(),
                end=g.date.max(), year=int(g.date.min().year), teams=list(teams),
                m=m, group=grp, ko=ko, bracket=bracket,
                champion=ko.sort_values("date").adv.iloc[-1], n_ko_teams=n_ko_teams)


def build_bracket(ko):
    """Recover the fixed bracket tree (nested tuples of team names) from the
    knockout matches. Structure is known before the knockout stage starts; only
    the tree shape is recovered here, no results are used as model inputs."""
    ko = ko.sort_values("date", kind="stable")
    rows = list(ko.itertuples())
    final = rows[-1]

    def node(team, before_date, used):
        # earlier knockout match involving `team`
        prev = [r for r in rows if r.date < before_date and r.Index not in used
                and team in (r.home_team, r.away_team)]
        if not prev:
            return team
        r = prev[-1]
        used.add(r.Index)
        return (node(r.home_team, r.date, used), node(r.away_team, r.date, used))

    used = {final.Index}
    tree = (node(final.home_team, final.date, used), node(final.away_team, final.date, used))

    def leaves(t):
        return [t] if isinstance(t, str) else leaves(t[0]) + leaves(t[1])

    def depth_ok(t):
        if isinstance(t, str):
            return 0
        a, b = depth_ok(t[0]), depth_ok(t[1])
        return -1 if (a < 0 or b < 0 or a != b) else a + 1

    lv = leaves(tree)
    if len(used) != len(rows) or len(set(lv)) != len(lv) or depth_ok(tree) < 0:
        return None
    return tree


def fit_goal_model(hist):
    """Poisson GLM: log E[goals_for] = a + b * d, d = (Elo diff incl. home)/400.
    Fit on competitive matches in the 8 years before the edition (no leakage)."""
    d = np.concatenate([hist.d.values, -hist.d.values])
    y = np.concatenate([hist.home_score.values, hist.away_score.values]).astype(float)
    X = np.column_stack([np.ones_like(d), d])
    beta = np.array([math.log(max(y.mean(), 0.1)), 0.0])
    for _ in range(50):
        mu = np.exp(X @ beta)
        grad = X.T @ (y - mu)
        H = X.T @ (X * mu[:, None])
        step = np.linalg.solve(H, grad)
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return beta


def main():
    df, so = load()
    df = run_elo(df)
    df["d"] = (df.elo_h - df.elo_a + np.where(df.neutral, 0.0, HOME_ADV)) / 400.0
    df.to_pickle(os.path.join(OUT, "matches_elo.pkl"))

    comp = df[df.tournament != "Friendly"]
    editions, feats, kos = [], [], []
    for t, g in split_editions(df):
        if g.date.min().year < 1970:
            continue
        e = parse_edition(t, g, so)
        if e is None:
            continue
        eid = f"{t} {e['year']}"
        hist = comp[(comp.date < e["start"]) & (comp.date >= e["start"] - pd.DateOffset(years=8))]
        a, b = fit_goal_model(hist)
        grp = e["group"]
        # pre-tournament Elo = rating before the team's first match of the edition
        pre = {}
        for r in g.sort_values("date").itertuples():
            pre.setdefault(r.home_team, r.elo_h)
            pre.setdefault(r.away_team, r.elo_a)
        # rating at the start of the knockout stage (after group games)
        post = {}
        for r in e["ko"].sort_values("date").itertuples():
            post.setdefault(r.home_team, r.elo_h)
            post.setdefault(r.away_team, r.elo_a)
        host_country = g.country.mode().iloc[0]
        for team in pd.unique(pd.concat([e["ko"].home_team, e["ko"].away_team])):
            att, dfn, gf, ga = [], [], 0, 0
            for r in grp[(grp.home_team == team) | (grp.away_team == team)].itertuples():
                home = r.home_team == team
                opp = r.away_team if home else r.home_team
                dd = (pre[team] - pre[opp]) / 400.0
                if not r.neutral:
                    dd += (HOME_ADV if home else -HOME_ADV) / 400.0
                lam_for, lam_ag = math.exp(a + b * dd), math.exp(a - b * dd)
                f, ag = (r.home_score, r.away_score) if home else (r.away_score, r.home_score)
                att.append(f - lam_for)
                dfn.append(lam_ag - ag)
                gf += f
                ga += ag
            feats.append(dict(eid=eid, team=team, elo_pre=pre[team], elo_ko=post[team],
                              d_elo=post[team] - pre[team], att=np.mean(att), dfn=np.mean(dfn),
                              gf=gf, ga=ga, n_grp=len(att)))
        for r in e["ko"].itertuples():
            kos.append(dict(eid=eid, date=r.date, home=r.home_team, away=r.away_team,
                            neutral=r.neutral, country=r.country, adv=r.adv,
                            hs=r.home_score, as_=r.away_score))
        editions.append(dict(eid=eid, tournament=t, year=e["year"], start=e["start"],
                             ko_start=e["ko_start"], end=e["end"], n_teams=len(e["teams"]),
                             n_ko_teams=e["n_ko_teams"], champion=e["champion"],
                             bracket=e["bracket"], goal_a=a, goal_b=b, host=host_country))
    ed = pd.DataFrame(editions).sort_values("start").reset_index(drop=True)
    ed.to_pickle(os.path.join(OUT, "editions.pkl"))
    pd.DataFrame(feats).to_pickle(os.path.join(OUT, "team_feats.pkl"))
    pd.DataFrame(kos).to_pickle(os.path.join(OUT, "ko_matches.pkl"))
    print(ed[["eid", "n_teams", "n_ko_teams", "champion", "ko_start"]].to_string())
    print("knockout matches:", len(kos))


if __name__ == "__main__":
    main()
