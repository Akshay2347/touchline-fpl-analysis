"""Price and fixture-aware linear model with pre-deadline contextual features.

Historical official FDR snapshots are unavailable. Use pre-deadline opponent
scoring/conceding rates, not today's FDR labels, for historical training.
"""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from engine import FEATURES, SOURCE, read_json, player_history, minutes_group

CONTEXT=['price_m','is_home','opponent_scored','opponent_conceded',
         'defensive_exposure','attacking_opportunity','pos_def','pos_mid','pos_fwd']
INPUTS=FEATURES+CONTEXT


def team_rates(fixtures,opponent,deadline):
    cut=pd.Timestamp(deadline)
    previous=[]
    for f in fixtures:
        if opponent not in [f['team_h'],f['team_a']] or not f.get('finished') or not f.get('kickoff_time'):
            continue
        when=pd.Timestamp(f['kickoff_time'])
        if when+pd.Timedelta(hours=3)>=cut:continue
        if f.get('team_h_score') is None or f.get('team_a_score') is None:continue
        home=f['team_h']==opponent
        previous.append((when,float(f['team_h_score'] if home else f['team_a_score']),
                          float(f['team_a_score'] if home else f['team_h_score'])))
    previous=sorted(previous,key=lambda x:x[0])[-5:]
    if len(previous)<3:return None
    return float(np.mean([r[1] for r in previous])),float(np.mean([r[2] for r in previous]))


def context(position,price,home,rates):
    scored,conceded=rates
    return {'price_m':float(price)/10,'is_home':int(home),
            'opponent_scored':scored,'opponent_conceded':conceded,
            'defensive_exposure':scored*int(position in [1,2]),
            'attacking_opportunity':conceded*int(position in [3,4]),
            'pos_def':int(position==2),'pos_mid':int(position==3),'pos_fwd':int(position==4)}


def enrich_training(data):
    b=read_json(SOURCE/'api_cache/bootstrap.json')
    cache=SOURCE/'api_cache'/b['events'][0]['deadline_time'][:4]
    fixtures=read_json(cache/'fixtures.json')
    lookup={f['id']:f for f in fixtures}
    deadlines={e['id']:e['deadline_time'] for e in b['events']}
    players={p['id']:p for p in b['elements']}
    histories={pid:player_history(cache,pid) for pid in data.player_id.unique()}
    rate_cache={};rows=[]
    for r in data.to_dict('records'):
        pid=int(r['player_id']);gw=int(r['target_gameweek']);h=histories[pid]
        target=h[h['round']==gw]
        if len(target)!=1:continue
        match=target.iloc[0];fixture=lookup.get(int(match.fixture))
        if fixture is None:continue
        opponent=int(fixture['team_a'] if match.was_home else fixture['team_h'])
        key=(opponent,gw)
        if key not in rate_cache:rate_cache[key]=team_rates(fixtures,opponent,deadlines[gw])
        rates=rate_cache[key]
        if rates is None:continue
        past=h[h['round']<gw].copy()
        past['time']=pd.to_datetime(past.kickoff_time,utc=True,errors='coerce')
        past=past[past.time+pd.Timedelta(hours=3)<pd.Timestamp(deadlines[gw])].sort_values('time')
        if past.empty:continue
        price=pd.to_numeric(past.iloc[-1].get('value'),errors='coerce')
        if pd.isna(price) or price<=0:continue
        r.update(context(players[pid]['element_type'],price,bool(match.was_home),rates))
        rows.append(r)
    result=pd.DataFrame(rows)
    if result.empty or not np.isfinite(result[INPUTS+['target_points']]).all().all():
        raise ValueError('Insufficient finite training context for fixture-aware model.')
    return result


def fit(data):
    if data.empty:raise ValueError('No training examples.')
    # Fixed regularization; not tuned to the displayed development outcomes.
    model=make_pipeline(StandardScaler(),Ridge(alpha=10.0))
    return model.fit(data[INPUTS],data.target_points)


def predict(model,data):
    raw=model.predict(data[INPUTS])
    return np.where(data.avg_minutes_last5.to_numpy()==0,0.,raw)


def build_context_model(data):
    enriched=enrich_training(data)
    train=enriched[enriched.target_gameweek.isin([6,7,8])]
    model=fit(train)
    frames=[]
    for gw in [7,8]:
        past=enriched[enriched.target_gameweek<gw]
        valid=enriched[enriched.target_gameweek==gw].copy()
        valid['prediction']=predict(fit(past),valid)
        valid['residual']=valid.target_points-valid.prediction
        valid['group']=minutes_group(valid.avg_minutes_last5)
        frames.append(valid)
    residuals=pd.concat(frames,ignore_index=True)
    evaluation=enriched[enriched.target_gameweek.isin([9,10])].copy()
    evaluation['prediction']=predict(model,evaluation)
    evaluation['group']=minutes_group(evaluation.avg_minutes_last5)
    for group in evaluation.group.unique():
        low,high=np.quantile(residuals.loc[residuals.group==group,'residual'],[.1,.9])
        mask=evaluation.group==group
        evaluation.loc[mask,'lower80']=evaluation.loc[mask,'prediction']+low
        evaluation.loc[mask,'upper80']=evaluation.loc[mask,'prediction']+high
    evaluation['covered80']=evaluation.target_points.between(evaluation.lower80,evaluation.upper80)
    return model,residuals,evaluation


def update_forecasts(bootstrap,cache,forecasts,target,model):
    if forecasts.empty:return forecasts
    event=next((e for e in bootstrap['events'] if e['id']==target),None)
    if event is None:return pd.DataFrame(columns=['player_id','prediction','group'])
    fixtures=read_json(cache/'fixtures.json');details={p['id']:p for p in bootstrap['elements']}
    rate_cache={};rows=[]
    for r in forecasts.to_dict('records'):
        p=details[int(r['player_id'])]
        matches=[f for f in fixtures if f.get('event')==target and p['team'] in [f['team_h'],f['team_a']]]
        if len(matches)!=1:continue
        fixture=matches[0];home=p['team']==fixture['team_h']
        opponent=fixture['team_a'] if home else fixture['team_h']
        if opponent not in rate_cache:rate_cache[opponent]=team_rates(fixtures,opponent,event['deadline_time'])
        rates=rate_cache[opponent]
        if rates is None:continue
        r['old_prediction']=r['prediction']
        r.update(context(p['element_type'],p['now_cost'],home,rates))
        rows.append(r)
    result=pd.DataFrame(rows)
    if result.empty:return pd.DataFrame(columns=['player_id','prediction','group'])
    result['prediction']=predict(model,result)
    result['group']=minutes_group(result.avg_minutes_last5)
    return result
