"""figures.py -- paper figures from evaluate.py outputs (grayscale-safe: marker shapes differ)."""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
FIG = sys.argv[2] if len(sys.argv) > 2 else "fig"
os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
M = pd.read_csv(os.path.join(OUT, "match_forecasts.csv"))
C = pd.read_csv(os.path.join(OUT, "champion_forecasts.csv"))
REF = "Elo (pre-tournament)"
rng = np.random.default_rng(7)

# ---- Figure 1: log-loss difference vs pre-tournament Elo, with cluster bootstrap CI
order = ["Coin flip", "Recalibrated Elo (WC-only)", "Elo (through group stage)",
         "Nested hybrid (selected)", "Hybrid, all group features", "Original v1 (hand-coded inputs)"]
labels = ["Coin flip", "Elo recalibrated on past World Cups", "Elo updated through group stage",
          "Nested hybrid (selected by inner CV)", "Hybrid, all group-stage features",
          "Original specification (hand-coded inputs)"]
fig, ax = plt.subplots(figsize=(6.5, 3.4))
for i, m in enumerate(order):
    for period, col, mk, off in [((M.wc < 2026), BLUE, "o", -0.12), ((M.wc == 2026), ORANGE, "s", 0.12)]:
        a = M[(M.model == m) & period].reset_index(drop=True)
        b = M[(M.model == REF) & period].reset_index(drop=True)
        d = a.ll.values - b.ll.values
        wc = a.wc.values
        ids = np.unique(wc)
        if len(ids) > 1:
            bs = [np.concatenate([d[wc == j] for j in rng.choice(ids, len(ids))]).mean() for _ in range(4000)]
        else:
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        y = len(order) - 1 - i + off
        ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(d.mean(), y, mk, color=col, ms=6, mec="white", mew=1)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(range(len(order)))
ax.set_yticklabels(labels[::-1], color=INK)
ax.set_xlabel("Log-loss difference vs. pre-tournament Elo (nats/match; < 0 is better)")
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
h1 = plt.Line2D([], [], color=BLUE, marker="o", lw=2, label="1986–2022 (150 matches, forward-chained)")
h2 = plt.Line2D([], [], color=ORANGE, marker="s", lw=2, label="2026 (31 matches, prospective)")
ax.legend(handles=[h1, h2], loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_logloss.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig1_logloss.png"), dpi=160, bbox_inches="tight")

CODE = {"Argentina": "ARG", "Germany": "GER", "Brazil": "BRA", "France": "FRA", "Italy": "ITA", "Spain": "ESP"}
# ---- Figure 2: P(actual champion) per tournament
fig, ax = plt.subplots(figsize=(6.5, 3.0))
series = [(REF, "Elo, pre-tournament", BLUE, "o"),
          ("Elo (through group stage)", "Elo, through group stage", AQUA, "^"),
          ("Original v1 (hand-coded inputs)", "Original specification", ORANGE, "s")]
years = sorted(C.wc.unique())
x = np.arange(len(years))
for k, (m, lab, col, mk) in enumerate(series):
    s = C[C.model == m].set_index("wc").reindex(years).p_champ
    ax.plot(x + (k - 1) * 0.18, s.values, mk, color=col, ms=6, mec="white", mew=1, label=lab, ls="none")
ax.axvline(len(years) - 1.5, color=MUTED, lw=0.6, ls=":")
ax.text(len(years) - 1.45, 0.40, "prospective", color=MUTED, fontsize=8, va="top")
ax.set_xticks(x)
ax.set_xticklabels([f"{y}\n{CODE[C[C.wc == y].champion.iloc[0]]}" for y in years], fontsize=7.5)
ax.set_ylabel("Forecast probability of\nthe eventual champion")
ax.set_ylim(0, 0.42)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=8, ncol=3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_champion.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig2_champion.png"), dpi=160, bbox_inches="tight")

# ---- Figure 3: calibration
CAL = pd.read_csv(os.path.join(OUT, "calibration.csv"))
fig, ax = plt.subplots(figsize=(3.6, 3.3))
ax.plot([0.5, 1], [0.5, 1], color=MUTED, lw=0.8, ls="--")
for m, lab, col, mk in [(REF, "Elo, pre-tournament", BLUE, "o"),
                        ("Nested hybrid (selected)", "Nested hybrid", AQUA, "^"),
                        ("Original v1 (hand-coded inputs)", "Original specification", ORANGE, "s")]:
    t = CAL[CAL.model == m]
    ax.plot(t.mean_pred, t.obs, "-" + mk, color=col, lw=2, ms=6, mec="white", mew=1, label=lab)
ax.set_xlabel("Forecast probability (favorite)")
ax.set_ylabel("Observed advance rate")
ax.set_xlim(0.5, 0.9); ax.set_ylim(0.4, 1.02)
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_calibration.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig3_calibration.png"), dpi=160, bbox_inches="tight")
print("figures written")
