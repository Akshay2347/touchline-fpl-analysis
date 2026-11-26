# Touchline — FPL Analytics & Squad Builder

A Python dashboard for exploring Fantasy Premier League data and building an upcoming-gameweek squad using **linear regression, Monte Carlo simulation and constrained optimization**.

Built by Akshay as a hands-on data science project. The goal is to make player comparisons and model uncertainty visible—not to promise winning FPL picks.

## What it does

- **Build an upcoming squad:** choose15 players, a legal starting XI, captain, vice-captain and bench within your budget.
- **Control the selection:** lock/exclude players, adjust downside risk and bench importance, and require low-owned starters.
- **Model price and opposition:** regularized linear regression uses recent performance, price, position, home/away and opponents' prior scoring/conceding records.
- **Explore uncertainty:** 10,000 seeded Monte Carlo draws per player, with individual ranges and exploratory scoring probabilities.
- **Analyze players:** searchable tables, history charts, season opponent records, comparisons and CSV exports.
- **Refresh data:** official FPL API updates, availability notes, timestamps, cached histories and rollback on download failure.

## Upload from Chrome

Create a public repository on GitHub. Extract the outer project ZIP, open the extracted `touchline-browser` folder, and drag its **contents** onto GitHub's Upload files page. Keep `app.py` and this README at the repository root. Commit the upload. Do not upload the outer ZIP as your only repository file.

The original player cache is stored in `original/api_cache.zip` so this repository fits in one browser upload. **Leave that inner ZIP as-is**: the app reads it directly. Refreshed data remains in the separate local `live_data/` directory. Legacy learning scripts under `original/` are archived; use the root app/engine and tests for the current workflow.

## Run locally

Python 3.12 was used for automated checks. The project was developed for local use with VS Code on Windows.

Extract or clone this repository, open its folder in VS Code, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For macOS/Linux, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

Open http://localhost:8501. The bundled data supports an offline historical demo. To build a current squad, click **Refresh FPL data**, wait for it to finish, and open **Build my team**. First refresh may take several minutes. No API key or paid hosting required.

Automatic15-minute checks are optional and run only while the app and browser session remain open. Forecasting requires a compatible season, five completed prior gameweeks and an upcoming deadline. An out-of-date season/model needs an explicit rebuild; this is not perpetual unattended forecasting.

## How selection works

1. Compute features from earlier gameweeks and fit a regularized linear model.
2. Estimate errors using forward predictions of historical gameweeks, then sample those errors with replacement.
3. Compute `decision score = predicted points - downside weight × max(0, predicted points - simulated 20th percentile)`.
4. Solve a joint integer program over squad, starters and captain. Enforce budget, 2 GK / 5 DEF / 5 MID / 3 FWD, max 3 per club and a legal XI.

The objective is starter decision scores + captain decision score + weighted bench decision scores. The displayed point estimate remains separate from this risk-preference score. Solver relative-gap tolerance is 0.1% with a 45-second limit.

## Results and honest limits

| Model | Development MAE |
|---|---:|
| Recent-average baseline |1.128|
| Original linear regression |1.181|
| Original hybrid |1.080|
| Price/opponent-aware model |1.077|

Training: GW6–8. Development evaluation: GW9–10, 1,326 examples. The hybrid rule was selected after inspecting these weeks, so these are **development results, not untouched test performance**. The improvement from 1.080 to 1.077 is very small. No claim of future advantage is made.

- Fresh-squad planning only: no selling values, free transfers, transfer hits or FPL account actions.
- Opponent strength is modelled using prior results; official FDR is a separate optional filter because historical FDR snapshots are unavailable.
- Blank/double upcoming fixtures and incomplete histories are excluded by this version.
- Monte Carlo is a continuous residual bootstrap, not a match-event simulator. Outcomes can be fractional or implausible; probabilities are experimental. Player correlations are not modelled, so there is no team confidence interval.
- The original cache is a Nov 20 2026 snapshot. Refreshed data is stored separately and does not silently retrain the model or rewrite evaluation results.
- Historical data may contain later corrections and does not perfectly reconstruct what was known at each deadline.

See [methodology](docs/METHODOLOGY.md) for features, validation, assumptions and references.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard |
| `fixture_model.py` | Price/opponent features, regression and residual calibration |
| `upcoming.py` | Upcoming candidate pool and joint squad optimization |
| `data_service.py` | API refresh, caching and safe snapshot publication |
| `engine.py` | Original regression experiment and simulation utilities |
| `original/` | Archived learning scripts and reproducible source dataset |
| `test_*.py` | Model, refresh and optimizer tests |

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_engine.py test_updates.py test_upcoming.py test_fixture_model.py
```

21 tests cover time separation, historical prices, reproduction, seeded simulation, budget/formation rules, locks/exclusions, optimization versus exhaustive search, deadline guards and failed-refresh rollback. Dashboard pages and controls were also checked using Streamlit AppTest.

## Data and acknowledgements

Uses the official FPL `bootstrap-static`, `fixtures` and `element-summary` endpoints. This is an independent, unofficial educational project, unaffiliated with the Premier League. Third-party data and branding remain with their respective owners.

Core libraries: Python, pandas, NumPy, scikit-learn, SciPy/HiGHS, Streamlit and Plotly.
