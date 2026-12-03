"""summarize.py -- tables, bootstrap intervals and figures from evaluate.py outputs."""
import sys, os, json
import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
M = pd.read_csv(os.path.join(OUT, "match_forecasts.csv"))
C = pd.read_csv(os.path.join(OUT, "champion_forecasts.csv"))
rng = np.random.default_rng(20261202)
REF = "Elo (pre-tournament)"
B = 10000


def block(df, label):
    res = []
    for m, g in df.groupby("model", sort=False):
        res.append(dict(model=m, n=len(g), logloss=g.ll.mean(), brier=g.brier.mean(),
                        acc=((g.p > 0.5) == (g.y == 1)).mean()))
    return pd.DataFrame(res).assign(period=label)


def boot_diff(df, model):
    """Paired bootstrap of mean log-loss difference (model - REF).
    Resamples whole tournaments (cluster bootstrap) and, separately, matches."""
    a = df[df.model == model].reset_index(drop=True)
    b = df[df.model == REF].reset_index(drop=True)
    d = a.ll.values - b.ll.values
    wc = a.wc.values
    ids = np.unique(wc)
    clus = []
    for _ in range(B):
        s = rng.choice(ids, len(ids))
        clus.append(np.concatenate([d[wc == i] for i in s]).mean())
    mat = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return d.mean(), np.percentile(clus, [2.5, 97.5]), np.percentile(mat, [2.5, 97.5]), np.mean(np.array(clus) < 0)


lines = []
hist = M[M.wc < 2026]
pros = M[M.wc == 2026]
T = pd.concat([block(hist, "1986-2022"), block(pros, "2026"), block(M, "1986-2026")])
lines.append(T.round(4).to_string(index=False))
lines.append("\nPaired log-loss difference vs pre-tournament Elo (negative = better):")
diffs = {}
for period, df in [("1986-2022", hist), ("1986-2026", M)]:
    for m in df.model.unique():
        if m == REF or (m.startswith("Original") and period == "1986-2026" and False):
            continue
        sub = df[df.model.isin([m, REF])]
        # restrict to matches both models forecast
        if sub[sub.model == m].shape[0] != sub[sub.model == REF].shape[0]:
            continue
        mean, ci_c, ci_m, pneg = boot_diff(sub, m)
        diffs[(period, m)] = (mean, ci_c, ci_m, pneg)
        lines.append(f"  {period:9s} {m:34s} {mean:+.4f}  cluster95%[{ci_c[0]:+.4f},{ci_c[1]:+.4f}]"
                     f"  match95%[{ci_m[0]:+.4f},{ci_m[1]:+.4f}]  P(boot<0)={pneg:.3f}")

# champion-level
C["logscore"] = -np.log(C.p_champ)
CS = C.groupby("model", sort=False).agg(mean_p=("p_champ", "mean"), mean_logscore=("logscore", "mean"),
                                         mean_rank=("rank", "mean"), top2=("rank", lambda r: (r <= 2).sum()),
                                         n=("rank", "size"))
lines.append("\nChampion forecasts (all tournaments in which model is defined):")
lines.append(CS.round(3).to_string())
CSh = C[C.wc < 2026].groupby("model", sort=False).agg(mean_p=("p_champ", "mean"), mean_logscore=("logscore", "mean"),
                                                     mean_rank=("rank", "mean"), top2=("rank", lambda r: (r <= 2).sum()))
lines.append("\nChampion forecasts 1986-2022 only:")
lines.append(CSh.round(3).to_string())
piv = C.pivot(index="wc", columns="model", values="p_champ").round(3)
lines.append("\nP(actual champion) by tournament:")
lines.append(piv.to_string())
rk = C.pivot(index="wc", columns="model", values="rank")
lines.append("\nRank of actual champion:")
lines.append(rk.to_string())
lines.append("\n2026 top-3 by model:")
for r in C[C.wc == 2026].itertuples():
    lines.append(f"  {r.model:34s} {r.top3}  P(Spain)={r.p_champ:.3f}")

# calibration (pooled, nested hybrid and Elo) -- orient each match to the favorite
cal = []
for m in [REF, "Nested hybrid (selected)", "Original v1 (hand-coded inputs)"]:
    g = M[M.model == m].copy()
    fav = np.where(g.p >= 0.5, g.p, 1 - g.p)
    won = np.where(g.p >= 0.5, g.y, 1 - g.y)
    bins = pd.cut(fav, [0.5, 0.6, 0.7, 0.8, 1.0], include_lowest=True)
    t = pd.DataFrame(dict(bin=bins, fav=fav, won=won)).groupby("bin", observed=True).agg(
        n=("won", "size"), mean_pred=("fav", "mean"), obs=("won", "mean"))
    t["model"] = m
    cal.append(t.reset_index())
CAL = pd.concat(cal)
lines.append("\nCalibration (favorite's forecast vs. observed advance rate):")
lines.append(CAL.round(3).to_string(index=False))
txt = "\n".join(lines)
open(os.path.join(OUT, "summary.txt"), "w").write(txt)
CAL.to_csv(os.path.join(OUT, "calibration.csv"), index=False)
T.to_csv(os.path.join(OUT, "scores.csv"), index=False)
print(txt)
