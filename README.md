# World Cup Knockout Forecasting Model

Companion code for the paper:

> Fabio Ricardo Araujo da Silva. *A Hybrid Prior–Performance Monte Carlo Model for
> Forecasting FIFA World Cup Knockout Outcomes: Methodology and Retrospective
> Validation 1986–2026.*

A transparent Monte Carlo model that forecasts the FIFA World Cup champion from the
first knockout round. Each team receives a scalar strength rating blending season-long
priors (FIFA ranking, squad market value), group-stage performance (expected goals
created/conceded, goals, individual production), and a pre-tournament
goalkeeper/defensive-pedigree term. Rating differences drive a Poisson goal-scoring
engine, and the fixed bracket is simulated many times to estimate each team's
championship probability.

**No knockout-stage result is ever used as a model input.** Knockout matches are
simulated from frozen pre-knockout ratings.

## Quick start

```bash
python worldcup_model.py              # 2026 prediction, 300k simulations
python worldcup_model.py --sims 50000 # faster, lower precision
python backtests.py                   # reproduce 1986-2022 validation tables
```

No third-party dependencies are required (standard library only). Tested on Python 3.8+.

## Model

Team strength combines, as standardized (z-scored) features:

| Signal | Weight |
|---|---|
| FIFA ranking | +0.70 |
| Squad market value (log) | +0.20 |
| xG created (group stage) | +0.13 |
| Goals scored (group stage) | +0.05 |
| Star output (group stage) | +0.03 |
| xG conceded (group stage) | −0.55 |
| Goalkeeper/defensive pedigree | +0.35 |

Each match draws goals for both sides from a Poisson distribution whose rate depends on
the rating difference (bounded via a `tanh` transform); ties go to a reduced-rate extra
time and then an unbiased penalty coin flip. See the paper, Section 3, for full
equations.

The goalkeeper/defensive-pedigree term is a fixed 1–10 ordinal rating assigned from
pre-tournament information only (goalkeeper awards/team-of-the-year selections and the
defensive core's club level); the rubric is given in the paper, Section 2.

## Validation summary

- **In-sample (2002–2022):** champion in the model's top two in all six tournaments.
- **Leave-one-tournament-out cross-validation (2002–2022):** champion top two in five of
  six held-out folds.
- **Out-of-sample (1986–1998, never used in tuning):** champion top two in all four
  tournaments.
- **Prospective:** applied to the in-progress 2026 World Cup, the model favours
  Argentina and Spain.

## Data

Feature values are derived from public sources, documented per tournament:

- **FIFA rankings** — FIFA/Coca-Cola Men's World Ranking, https://inside.fifa.com/fifa-world-ranking/men
- **Squad market values** — Transfermarkt, https://www.transfermarkt.com
- **Group-stage match statistics & xG (2026)** — FIFA official statistics and the RealGM
  2026 xG tracker.
- **Historical results & fixed brackets** — RSSSF (Rec.Sport.Soccer Statistics
  Foundation) archive, https://www.rsssf.org/tablesw/worldcup.html ; ESPN bracket pages.

xG values for tournaments predating systematic xG tracking are estimates derived from
documented shot volume and territorial dominance, as described in the paper.

## Files

- `worldcup_model.py` — the model, match engine, and the 2026 dataset/bracket.
- `backtests.py` — historical datasets (1986-2022) and validation runner; reproduces the paper's tables.
- `LICENSE` — MIT License.
- `requirements.txt` — (empty; standard library only).

## Citing

If you use this code, please cite the paper above.

## License

MIT License — see `LICENSE`.
