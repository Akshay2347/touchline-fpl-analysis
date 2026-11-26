"""Hindsight squad optimization. Historical squad points, not a future forecast."""
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from engine import player_history, read_json
from data_service import completed

QUOTAS={1:2,2:5,3:5,4:3}


def candidates(bootstrap, cache, gameweek):
    if gameweek not in completed(bootstrap):
        raise ValueError('Select a finished, data-checked gameweek.')
    fixtures={f['id']:f for f in read_json(cache/'fixtures.json')}
    rows=[]; skipped=0
    for p in bootstrap['elements']:
        h=player_history(cache,p['id'])
        if h.empty or not {'round','kickoff_time','fixture','was_home','value','total_points','minutes','goals_scored','assists'}.issubset(h.columns): skipped+=1;continue
        h=h[h['round']==gameweek].sort_values('kickoff_time')
        if h.empty: skipped+=1;continue
        if h.fixture.duplicated().any(): skipped+=1;continue
        # Use fixture participation to infer club THEN, not today's club.
        clubs=set()
        for m in h.to_dict('records'):
            f=fixtures.get(int(m['fixture']),{})
            if f.get('finished') and f.get('event')==gameweek:
                club=f.get('team_h' if m['was_home'] else 'team_a')
                if club is not None: clubs.add(int(club))
        needed=['value','total_points','minutes','goals_scored','assists']
        numeric=h[needed].apply(pd.to_numeric,errors='coerce')
        if len(clubs)!=1 or not all(fixtures.get(int(f),{}).get('finished') and fixtures.get(int(f),{}).get('event')==gameweek for f in h.fixture) or numeric.isna().any().any():
            skipped+=1;continue
        price=float(numeric.value.iloc[-1])
        if not np.isfinite(numeric.to_numpy()).all() or price<=0 or price!=round(price) or p['element_type'] not in QUOTAS:
            skipped+=1;continue
        rows.append({'id':int(p['id']),'Player':p['web_name'],'position':int(p['element_type']),
                     'club':clubs.pop(),'cost':int(price),'points':int(numeric.total_points.sum()),
                     'minutes':int(numeric.minutes.sum()),'goals':int(numeric.goals_scored.sum()),
                     'assists':int(numeric.assists.sum())})
    return pd.DataFrame(rows),skipped


def select_squad(frame,budget=100.0):
    required=['id','position','club','cost','points']
    if frame.empty or frame[required].isna().any().any() or frame.id.duplicated().any():
        raise ValueError('Insufficient or invalid candidate data.')
    if not np.isfinite(frame[required].to_numpy()).all() or (frame.cost<=0).any() or not frame.position.isin(QUOTAS).all() or not np.equal(frame.points, np.round(frame.points)).all():
        raise ValueError('Invalid candidate cost or points.')
    if not np.isfinite(budget) or budget<=0:
        raise ValueError('Budget must be positive.')
    f=frame.reset_index(drop=True)
    budget_units=int(round(budget*10))
    masks=[];low=[];high=[]
    for pos,count in QUOTAS.items():
        masks.append((f.position==pos).astype(float).to_numpy());low.append(count);high.append(count)
    masks.append(f.cost.to_numpy());low.append(0);high.append(budget_units)
    for club in f.club.unique():
        masks.append((f.club==club).astype(float).to_numpy());low.append(0);high.append(3)
    # Integer points dominate ALL possible budget-cost tie breaks.
    objective=-(budget_units+1)*f.points.to_numpy()+f.cost.to_numpy()
    result=milp(objective,integrality=np.ones(len(f)),bounds=Bounds(0,1),
                constraints=LinearConstraint(np.array(masks),low,high),
                options={'time_limit':30,'mip_rel_gap':0})
    if result.status!=0:
        raise ValueError('No proven optimal squad within the budget/time limit. Try a higher budget or another gameweek.')
    picked=f.loc[result.x>.5].copy()
    if len(picked)!=15 or picked.cost.sum()>budget_units or picked.club.value_counts().max()>3 or picked.position.value_counts().to_dict()!=QUOTAS:
        raise ValueError('Solver result failed squad checks.')
    return picked.sort_values(['position','points','id'],ascending=[True,False,True])


def starting_xi(squad):
    """Best valid XI INSIDE selected XV, including captain's additional points.
    Does not claim the XV objective maximizes starting-XI FPL score.
    """
    best=None
    for defenders,midfielders,forwards in product(range(3,6),range(2,6),range(1,4)):
        if defenders+midfielders+forwards!=10:continue
        pieces=[]
        for pos,count in {1:1,2:defenders,3:midfielders,4:forwards}.items():
            pieces.append(squad[squad.position==pos].sort_values(['points','id'],ascending=[False,True]).head(count))
        xi=pd.concat(pieces)
        if len(xi)!=11:continue
        captain=xi.sort_values(['points','id'],ascending=[False,True]).iloc[0]
        score=int(xi.points.sum()+captain.points)
        if best is None or score>best[0]:
            best=(score,xi,int(captain.id),f'{defenders}-{midfielders}-{forwards}')
    return best
