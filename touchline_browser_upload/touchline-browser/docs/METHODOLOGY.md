# Touchline v4 — Build your upcoming FPL team

Local Python/Streamlit analytics with a forward-looking squad builder, regression estimates, Monte Carlo uncertainty, player history, comparisons and official FPL data refresh.

**Build my team targets the next gameweek, not the previous week's highest scorers.** It replaces the old hindsight Best XV page. The old historical optimizer module remains only as an archived experiment.

## New in v4: price and opponent difficulty affect selection

Your confirmed scope is a **fresh squad within budget**, not transfer planning. Current buy prices remain the optimizer's hard budget costs. Prices also enter the new linear model, and the team table shows predicted points per £m for comparison. Price is statistical context, not a causal performance bonus.

Upcoming predictions now use a separate Ridge linear regression (StandardScaler, fixed alpha=10) with the original7 recent-performance features plus price, home/away, opponent goals scored/conceded over their last5 prior matches, position and position interactions. Historical price uses the last available record before the target deadline, not the target match's price. Opponent rates only include finished matches whose kickoff+3h is earlier than the prediction deadline (at least3 matches required). Historical schedules/positions are still retrospective metadata and the cache can contain corrections; this is not a perfect archive of what was known then.

Official historical FDR snapshots are unavailable. We do **not** feed today's FDR into old training rows. Instead, the model uses the opponent-performance features above. The **Maximum official fixture difficulty** slider adds a separate current-FDR candidate filter; missing FDR is excluded when the limit is below5.

On the identical1326 development examples, new model MAE1.077 versus original hybrid1.080 and recent-average1.128. This0.003 change is tiny and not evidence of a reliable future improvement. Original results are preserved. The Monte Carlo pool is regenerated from forward GW7–8 errors of the new context model, not reused from the old model. Its nominal80% development interval coverage is87.5% overall. See Model report for groups. All of these are development results; no new untouched test is claimed.

## Build my team

1. Click **Refresh FPL data** and wait for the full history download. Successful refreshes are cached locally.
2. Open **Build my team**. It selects the upcoming deadline supported by complete previous-gameweek histories (GW12 at development time, Nov26 2026). If histories are stale, the previous GW isn't finalized, or the deadline has passed, it stops instead of showing an old team as current.
3. Enter your available squad budget. Default £100m; custom values are scenario budgets.
4. Choose recent-minutes and availability filters. By default: average at least30 minutes over prior5 GWs; exclude status flags and reported availability below100%. Missing availability chances remain unknown; status='a' with no chance reported is allowed, not a guarantee of playing.
5. Set downside penalty (default0.25), bench importance (default0.15) and optional minimum low-owned starters. Low ownership defaults to≤10%. Missing ownership never qualifies. Low ownership is a preference, not a predictive edge.
6. Optionally lock players into the squad or exclude them. Locks do not force a starting place. Locked players still need to pass eligibility filters.
7. Review XI, captain, vice-captain, ordered bench, cost, predicted points, Monte Carlo ranges and alternative player table. Export CSV if useful.

This is a **fresh-squad optimizer**, not a transfer planner. It does not know your existing squad, sale values, money in the bank, free transfers or hit costs. Enter a suitable budget and locks; assess transfer consequences yourself. No transfers or FPL account actions occur.

### How the models affect selection

- The price/opponent-aware regularized linear model supplies each player's point estimate using recent performance and contextual features; the original model report remains archived.
- Monte Carlo draws10,000 errors from forward-validation residual pools, separated by prior playing time. Each player uses a reproducible seed42+playerID.
- `decision_score = prediction - downside_weight * max(0, prediction - simulated_20th_percentile)`.
- The joint integer program maximizes **XI decision scores + captain decision score + bench_weight × bench decision scores**. It selects squad membership, starters and captain together.
- Enforces15 unique players,2 GK/5 DEF/5 MID/3 FWD, budget, max3 per club,11 starters with valid formation, one captain who starts, locks/exclusions and minimum low-owned starters.
- SciPy/HiGHS solver:45s limit,0.1% relative optimality-gap tolerance. The page reports the gap; no feasible optimum within the configured criteria produces a clear error. “Optimal” only refers to this numerical objective over eligible candidates, not real future points.
- Vice-captain and bench order follow decision scores. Reported XI+captain estimate sums regression estimates; no bench, autosub, chip or transfer-hit points are included. Decision score is not predicted points.

### Limitations that matter for selection

The regression was fit on only GW6–8. There is no independent upcoming-week performance validation. MC distributions are continuous, can be fractional/implausible, and are not calibrated probability guarantees. More draws do not create more match evidence. The risk penalty is a preference, not a learned improvement. Correlated player outcomes are not modelled: there is no team-level confidence interval or claim of independent player outcomes.

Opponent strength and home/away now affect the regression. Official FDR is separately available as a candidate filter; it is not used as historical training data. Players with blank or double upcoming fixtures are excluded because the current model lacks a validated fixture-count adjustment. Missing five-GW histories are excluded. Availability filters rely on FPL's notes, not an injury model. These limitations can affect which team the optimizer chooses.

## Other screens

Overview search/filter/export, Player lab (history, opponent records, xG/xA, price), Comparison, Monte Carlo, Data updates and Model report. Opponent records cover the available season only. A small sample is not evidence of an opponent-specific advantage.

## Refresh and provenance

Manual **Refresh FPL data** downloads players, fixtures and histories. First refresh can take several minutes. Optional15-minute checks require the browser session and app to remain open. Metadata/availability and fixtures are checked; histories are reused unless the checked-completed GWs, season/player list change, or6h pass. Manual refresh forces histories subject to a60-second duplicate-click guard. Failures preserve the previous complete snapshot. Retries/timeouts and request pacing are included. Latest two snapshots are kept in `live_data/` (gitignored).

This is periodic refresh, not a continuously streaming live service. FPL availability notes are not a general news feed. Dates and history freshness are visible. Original dataset/model results are never overwritten or silently retrained. Cross-season prediction is disabled. The bundled fallback is the user's Nov20 2026 GW10 snapshot; it cannot build a current team until refreshed.

## Reproducible original experiment

Original data:672 players;3216 examples; training targets GW6–8 (1890 rows), development GW9–10 (1326). Seven features: prior5-GW averages of points/minutes/goals/assists/xG/xA and points standard deviation. Doubles are aggregated in historical records; missing windows omitted. No random time split.

| Method | Development MAE |
|---|---:|
| Recent average |1.128|
| Linear regression |1.181|
| Hybrid |1.080|

Hybrid predicts0 for players with no minutes in the prior5GWs, regression otherwise. The rule was selected after inspecting GW9–10: the4.23% relative MAE reduction is a DEVELOPMENT result, not untouched-test improvement. Inactive players flatter pooled error; see group breakdowns. The model is reconstructed from frozen CSV instead of loading an uploaded pickle.

MC residuals: trainGW6→predictGW7, trainGW6–7→predictGW8. GW9–10 outcomes do not enter residual pools, but rule-selection bias still affects the complete experiment. Nominal80% interval development coverage88.1% overall,97.4% inactive,78.9% rotation,87.9% regular. Inactive central intervals collapse to0 and can miss returners. Retrospective API corrections, current-player population and omitted windows limit historical validity. Original training guards check kickoff time, not exact historical data availability.

## Tests and files

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_engine.py test_updates.py test_upcoming.py test_fixture_model.py
```

Tests cover frozen prediction reproduction, target separation, seed reproducibility, history aggregation, atomic-refresh rollback/throttling, historical squad constraints, forward joint-objective optimality against exhaustive enumeration, locks/exclusions, risk sensitivity, missing ownership and deadline guards. UI tests cover all seven pages and risk/differential controls. Windows launch is checked by the user; no screenshots fabricated.

- `fixture_model.py`: pre-deadline price/opponent features, regularized model and matching MC errors.
- `test_fixture_model.py`: time-cutoff, target separation, historical price and context sensitivity checks.
- `upcoming.py`: forecast pool and joint future-squad optimization.
- `app.py`: Streamlit interface.
- `engine.py`: frozen regression and MC mechanics.
- `data_service.py`: safe refresh/cache.
- `optimizer.py`: old hindsight experiment, not used by the current UI.
- `original/`: user's original scripts/data; unchanged.
- `handoff.md`: current state.

## GitHub

Run locally first, then use an empty GitHub repo. Do not upload `.venv`, secrets, or generated live-data cache; `.gitignore` covers them. No GitHub push or public hosting has been performed. This is an unofficial project using third-party FPL data and is not affiliated with the Premier League.

```text
git init
git add .
git commit -m "Add upcoming FPL squad builder with regression and Monte Carlo"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/touchline-fpl-lab.git
git push -u origin main
```

References: [FPL squad rules](https://www.premierleague.com/en/news/2174419), [XI/captain](https://www.premierleague.com/en/news/2174899), [SciPy milp](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html), [Streamlit fragments](https://docs.streamlit.io/develop/api-reference/execution-flow/st.fragment). Data endpoints: official FPL bootstrap-static, fixtures, element-summary.
