# World Cup knockout forecasting: a leakage-free evaluation

Companion code for:

> Araujo da Silva, F. R. *Does group-stage form predict FIFA World Cup knockout outcomes? A leakage-free, nested evaluation of a hybrid prior–performance model, 1986–2026.* Revised manuscript, Wharton Sports Analytics Research Journal.
>
> Earlier version: SSRN Working Paper No. 7013338, https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7013338

## Question

At the end of a World Cup group stage, do group-stage results improve forecasts of the knockout stage beyond pre-tournament team strength? If so, by how much?

## Headline results

| Model (out-of-sample) | Log loss 1986–2022 (150 matches) | Log loss 2026 (31 matches) |
|---|---|---|
| Coin flip | 0.693 | 0.693 |
| Elo, pre-tournament | 0.614 | 0.448 |
| Elo, updated through group stage | 0.588 | 0.450 |
| Nested hybrid (selected by inner CV) | 0.585 | 0.464 |
| Original v1 specification\* | 0.514 | 0.439 |

\*Inputs were compiled by hand with the outcomes known, so the 1986–2022 figure is not out-of-sample. See the paper, Section 3.4.

## Design

- **Data.** Every input is derived by code from the public international results archive (`martj42/international_results`, pinned to commit `ca84241`). The archive includes penalty shootouts. World Cup knockout matches from 1986 to 2022 were cross-checked against the Fjelstul World Cup Database.
- **Strength.** World Football Elo (eloratings.net constants: K = 60/50/40/30/20, home advantage 100, goal-difference multiplier), never tuned.
- **Group-stage features.** These are the Elo change during the group stage, group goal difference, and goals scored above or conceded below a Poisson expectation. The Poisson expectation is fitted on the 8 years before each tournament.
- **Evaluation.** Forward chaining across 11 World Cups. For each test World Cup, feature selection (inner leave-one-edition-out CV on log loss) and every coefficient are refitted using only tournament editions that ended before its knockout stage began. Forecasts are frozen at the end of the group stage.
- **Scores.** Log loss and Brier score on every knockout match, plus the log score of the actual champion. Champion probabilities are computed exactly over the fixed bracket, which equals the Monte Carlo limit. Uncertainty comes from a tournament-level bootstrap.

## Reproduce

```bash
pip install -r requirements.txt
./run_all.sh          # ~1 minute; writes out/ and fig/
```

## Files

- `pipeline.py`: Elo pass, tournament parsing and validation, group-stage features.
- `evaluate.py`: nested forward-chaining evaluation, benchmarks, exact bracket probabilities, and exact scoring of the original model.
- `summarize.py`: tables, bootstrap intervals and calibration (`out/summary.txt`).
- `figures.py`: paper figures (`fig/`).
- `out/`: forecasts for every match and model, champion forecasts, and the selected features and coefficients for each window (`selection_log.json`).
- `original_v1/`: the original submission's code and hand-compiled inputs, kept unchanged for transparency.

## Note on the original version

The first version of this repository reported that the champion ranked in the model's top two in every World Cup from 1986 to 2022. That result depended on hand-compiled inputs that cannot be audited for look-ahead: estimated xG for tournaments before tracking existed, and 1–10 pedigree and goalkeeper ratings. Its weights were also tuned on the evaluation tournaments. Under proper scoring, the original model's advantage over Elo disappears in the prospective 2026 tournament. Its 2026 run also paired the round-of-32 winners incorrectly. The revised study replaces it entirely.

## License

MIT. See `LICENSE`.
