# Touchline — FPL Analytics & Squad Builder

a Python project for exploring Fantasy Premier League data and building an upcoming-gameweek squad.

### Features
- Price- and opponent-aware linear regression
- Monte Carlo simulations for player uncertainty
- Budget-constrained squad, starting XI and captain selection
- Player comparisons, performance charts and FPL data refreshes

### Explore the project
[Source code and detailed documentation](touchline_browser_upload/touchline-browser)

### Run locally
Download this repository using Code → Download ZIP and extract it.

From the extracted repository folder, run:

    cd touchline_browser_upload/touchline-browser
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

### Evaluation
The model achieved 1.077 MAE on two development gameweeks against a 1.128 recent-average baseline. These are development results, not proof of future accuracy.

Built with Python, pandas, scikit-learn, SciPy, Streamlit and Plotly.
