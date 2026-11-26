"""Small, offline prediction and residual-bootstrap simulation engine."""
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'original'
FEATURES = ['avg_points_last5', 'avg_minutes_last5', 'avg_goals_last5',
            'avg_assists_last5', 'avg_xg_last5', 'avg_xa_last5', 'points_std_last5']
TRAIN_GWS = [6, 7, 8]
DEVELOPMENT_GWS = [9, 10]


def read_json(path):
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8-sig'))
    # Browser distribution stores original cache in one archive (<100 upload files).
    try:
        member = path.resolve().relative_to((SOURCE / 'api_cache').resolve()).as_posix()
    except ValueError:
        raise FileNotFoundError(path)
    archive = SOURCE / 'api_cache.zip'
    if not archive.exists():
        raise FileNotFoundError(path)
    with zipfile.ZipFile(archive) as bundle:
        try:
            return json.loads(bundle.read(member).decode('utf-8-sig'))
        except KeyError:
            raise FileNotFoundError(path) from None


def load_data():
    data = pd.read_csv(SOURCE / 'training_data.csv')
    required = FEATURES + ['target_points', 'target_gameweek', 'player_id']
    if data[required].isna().any().any() or not np.isfinite(data[required]).all().all():
        raise ValueError('Dataset contains missing or non-finite required values.')
    if data.duplicated(['player_id', 'target_gameweek']).any():
        raise ValueError('Duplicate player/gameweek rows.')
    if data.season_start.nunique() != 1:
        raise ValueError('Use one season per snapshot.')
    bootstrap = read_json(SOURCE / 'api_cache/bootstrap.json')
    season = str(bootstrap['events'][0]['deadline_time'])[:4]
    if str(int(data.season_start.iloc[0])) != season:
        raise ValueError('Bootstrap and dataset seasons do not match.')
    return data, bootstrap, SOURCE / 'api_cache' / season


def fit_model(data):
    train = data[data.target_gameweek.isin(TRAIN_GWS)]
    if sorted(train.target_gameweek.unique()) != TRAIN_GWS:
        raise ValueError('Frozen experiment needs gameweeks 6, 7 and 8.')
    return LinearRegression().fit(train[FEATURES], train.target_points)


def predict(model, rows):
    regression = model.predict(rows[FEATURES])
    return np.where(rows.avg_minutes_last5.to_numpy() == 0, 0., regression)


def minutes_group(minutes):
    return np.where(np.asarray(minutes) == 0, 'inactive',
                    np.where(np.asarray(minutes) < 60, 'rotation', 'regular'))


def calibration_errors(data):
    """Expanding-window errors: train 6 -> predict 7; train 6,7 -> predict 8.

    No GW9/10 targets enter residual pools. Pool by PREVIOUS minutes only.
    The hybrid rule itself was selected using GW9/10; these remain development.
    """
    frames = []
    for gw in [7, 8]:
        train = data[data.target_gameweek.isin([x for x in TRAIN_GWS if x < gw])]
        valid = data[data.target_gameweek == gw].copy()
        model = LinearRegression().fit(train[FEATURES], train.target_points)
        valid['prediction'] = predict(model, valid)
        valid['residual'] = valid.target_points - valid.prediction
        valid['group'] = minutes_group(valid.avg_minutes_last5)
        valid['training_through'] = gw - 1
        frames.append(valid)
    return pd.concat(frames, ignore_index=True)


def simulate(point, group, residuals, draws=10000, seed=42):
    """Continuous point-equivalent draws; no arbitrary clipping or rounding.

    Not a football-event simulator: draws can be fractional or implausible.
    Residual groups are coarse, and their tail probabilities are experimental.
    """
    if draws < 1:
        raise ValueError('Draw count must be positive.')
    pool = residuals.loc[residuals.group == group, 'residual'].to_numpy()
    if len(pool) < 30:
        raise ValueError(f'Insufficient calibration examples for {group}.')
    return float(point) + np.random.default_rng(seed).choice(pool, size=draws, replace=True)


def evaluate(data, model, residuals):
    out = data[data.target_gameweek.isin(DEVELOPMENT_GWS)].copy()
    out['baseline'] = out.avg_points_last5
    out['regression'] = model.predict(out[FEATURES])
    out['hybrid'] = predict(model, out)
    out['group'] = minutes_group(out.avg_minutes_last5)
    for group in out.group.unique():
        pool = residuals.loc[residuals.group == group, 'residual'].to_numpy()
        low, high = np.quantile(pool, [.1, .9])
        mask = out.group == group
        # Exact empirical quantiles avoid Monte Carlo noise in coverage checks.
        out.loc[mask, 'lower80'] = out.loc[mask, 'hybrid'] + low
        out.loc[mask, 'upper80'] = out.loc[mask, 'hybrid'] + high
    out['covered80'] = out.target_points.between(out.lower80, out.upper80)
    return out


def player_history(cache, player_id):
    path = cache / f'player_{int(player_id)}.json'
    try:
        return pd.DataFrame(read_json(path).get('history', []))
    except FileNotFoundError:
        return pd.DataFrame()


def weekly_history(history):
    if history.empty:
        return pd.DataFrame()
    fields = ['total_points', 'minutes', 'goals_scored', 'assists',
              'expected_goals', 'expected_assists']
    h = history.copy()
    for field in fields:
        h[field] = pd.to_numeric(h[field], errors='coerce')
    return h.groupby('round')[fields].sum(min_count=1).sort_index()


def snapshot_forecasts(bootstrap, cache, model):
    """Only forecast the gameweek immediately after the snapshot's last complete GW.

    Missing/blank windows are unavailable, never silently converted to zeros.
    """
    completed = [e['id'] for e in bootstrap['events']
                 if e['finished'] and e.get('data_checked', True)]
    target = max(completed) + 1
    event = next((e for e in bootstrap['events'] if e['id'] == target), None)
    if event is None:
        return pd.DataFrame(), target
    deadline = pd.Timestamp(event['deadline_time'])
    fixtures = {f['id']: f for f in read_json(cache / 'fixtures.json')}
    rows = []
    for p in bootstrap['elements']:
        h = player_history(cache, p['id'])
        if h.empty:
            continue
        previous = list(range(target - 5, target))
        h = h[h['round'].isin(previous)].copy()
        if any(not fixtures.get(int(f), {}).get('finished') for f in h.fixture):
            continue
        times = pd.to_datetime(h.kickoff_time, utc=True, errors='coerce')
        # Conservative completion buffer; saved histories are not deadline snapshots.
        if times.isna().any() or ((times + pd.Timedelta(hours=3)) >= deadline).any():
            continue
        numeric = ['total_points', 'minutes', 'goals_scored', 'assists', 'expected_goals', 'expected_assists']
        if h[numeric].apply(pd.to_numeric, errors='coerce').isna().any().any():
            continue
        w = weekly_history(h)
        if not set(previous).issubset(w.index):
            continue
        w = w.loc[previous]
        averages = w.mean()
        rows.append(dict(player_id=p['id'], target_gameweek=target,
            avg_points_last5=averages.total_points, avg_minutes_last5=averages.minutes,
            avg_goals_last5=averages.goals_scored, avg_assists_last5=averages.assists,
            avg_xg_last5=averages.expected_goals, avg_xa_last5=averages.expected_assists,
            points_std_last5=w.total_points.std(ddof=0)))
    out = pd.DataFrame(rows)
    if not out.empty:
        out['prediction'] = predict(model, out)
        out['group'] = minutes_group(out.avg_minutes_last5)
    return out, target


def build():
    data, bootstrap, cache = load_data()
    model = fit_model(data)  # reconstruct from CSV; do not load uploaded pickle
    residuals = calibration_errors(data)
    results = evaluate(data, model, residuals)
    forecasts, target = snapshot_forecasts(bootstrap, cache, model)
    return data, bootstrap, cache, model, residuals, results, forecasts, target


if __name__ == '__main__':
    _, _, _, _, residuals, results, forecasts, target = build()
    output = ROOT / 'outputs'
    output.mkdir(exist_ok=True)
    results.to_csv(output / 'development_evaluation.csv', index=False)
    residuals.to_csv(output / 'calibration_errors.csv', index=False)
    forecasts.to_csv(output / 'snapshot_forecasts.csv', index=False)
    for name in ['baseline', 'regression', 'hybrid']:
        print(f'{name} MAE: {(results[name] - results.target_points).abs().mean():.3f}')
    print(f'80% interval development coverage: {results.covered80.mean():.1%}')
    print(f'{len(forecasts)} snapshot forecasts for GW{target}; NOT live predictions.')
    print('Saved outputs/. Original files unchanged.')
