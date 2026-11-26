"""Forward-looking FPL squad builder using frozen regression + residual simulation.

Joint binary decisions: squad membership, starting XI, captain.
No future actual points enter this optimizer.
"""
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix
from engine import simulate, read_json


def future_event(bootstrap, target, now=None):
    now=now or datetime.now(timezone.utc)
    events=[e for e in bootstrap['events'] if not e.get('finished')
            and datetime.fromisoformat(e['deadline_time'].replace('Z','+00:00'))>now]
    if not events:
        raise ValueError('No upcoming deadline available. Refresh FPL data.')
    event=min(events,key=lambda e:e['deadline_time'])
    if event['id']!=target:
        raise ValueError(f"Saved histories cannot yet support upcoming GW{event['id']}. Refresh after the previous gameweek is finished and data-checked.")
    return event


def prediction_pool(bootstrap, cache, forecasts, residuals, target, minimum_minutes=30,
                    available_only=True, now=None):
    event=future_event(bootstrap,target,now)
    fixtures=[f for f in read_json(cache/'fixtures.json') if f.get('event')==target]
    team_names={t['id']:t['short_name'] for t in bootstrap['teams']}
    details={p['id']:p for p in bootstrap['elements']}
    rows=[]
    exclusions={'Missing history/context':len(details)-len(forecasts),'Blank/double fixtures':0,'Availability':0,'Recent minutes':0}
    for f in forecasts.to_dict('records'):
        p=details.get(int(f['player_id']))
        if p is None:continue
        matches=[m for m in fixtures if p['team'] in [m['team_h'],m['team_a']]]
        # Frozen model has no reliable fixture-count adjustment. Do not invent one.
        if len(matches)!=1 or matches[0].get('started') or matches[0].get('finished'):
            exclusions['Blank/double fixtures']+=1;continue
        chance=p.get('chance_of_playing_next_round')
        if available_only and (p.get('status')!='a' or (chance is not None and float(chance)<100)):
            exclusions['Availability']+=1;continue
        if f['avg_minutes_last5']<minimum_minutes:
            exclusions['Recent minutes']+=1;continue
        if not np.isfinite(p['now_cost']) or p['now_cost']<=0:continue
        draws=simulate(f['prediction'],f['group'],residuals,draws=10000,seed=42+int(p['id']))
        p10,p20,p80,p90=np.quantile(draws,[.1,.2,.8,.9])
        m=matches[0];home=p['team']==m['team_h']
        opponent=m['team_a'] if home else m['team_h']
        try:ownership=float(p.get('selected_by_percent'))
        except (TypeError,ValueError):ownership=np.nan
        rows.append({'id':int(p['id']),'Player':p['web_name'],'club':int(p['team']),
            'position':int(p['element_type']),'cost':int(p['now_cost']),
            'prediction':float(f['prediction']),'p10':p10,'p20':p20,'p80':p80,'p90':p90,
            'p6':float(np.mean(draws>=6)), 'ownership':ownership,
            'recent_points':f['avg_points_last5'],'recent_minutes':f['avg_minutes_last5'],
            'recent_xg':f['avg_xg_last5'],'recent_xa':f['avg_xa_last5'],
            'fixture':f"{team_names.get(opponent,opponent)} ({'H' if home else 'A'})",
            'fdr':m.get('team_h_difficulty' if home else 'team_a_difficulty'),
            'opponent_scored':f.get('opponent_scored',np.nan),
            'opponent_conceded':f.get('opponent_conceded',np.nan),
            'status':p.get('status','unknown'),'news':p.get('news',''),
            'chance':chance})
    return pd.DataFrame(rows),event,exclusions


def optimize_upcoming(pool,budget=100.,risk_weight=.25,bench_weight=.15,
                      differential_count=0,ownership_threshold=10.,locked=(),excluded=()):
    if set(locked)&set(excluded):raise ValueError('A player cannot be both locked and excluded.')
    f=pool[~pool.id.isin(excluded)].reset_index(drop=True).copy() if not pool.empty else pool.copy()
    if f.empty:raise ValueError('No eligible players. Relax the filters or refresh data.')
    if not set(locked).issubset(set(f.id)):
        raise ValueError('A locked player is excluded by availability, minutes, fixture or history filters. Adjust those filters.')
    if len(set(locked))>15:raise ValueError('You can lock at most 15 players.')
    if f.id.duplicated().any() or not np.isfinite(f[['id','cost','position','prediction','p20']]).all().all():
        raise ValueError('Invalid prediction pool.')
    if not 0<=risk_weight<=1 or not 0<=bench_weight<=1 or not 0<=differential_count<=11 or not np.isfinite(budget) or budget<=0:
        raise ValueError('Invalid optimization settings.')
    if not f.position.isin([1,2,3,4]).all() or (f.cost<=0).any():raise ValueError('Invalid position/price.')
    f['decision_score']=f.prediction-risk_weight*np.maximum(0,f.prediction-f.p20)
    n=len(f);rows=[];lower=[];upper=[]
    def constraint(entries,lo,hi):
        rows.append(entries);lower.append(lo);upper.append(hi)
    for pos,count in {1:2,2:5,3:5,4:3}.items():
        constraint({i:1 for i in range(n) if f.iloc[i].position==pos},count,count)
    constraint({i:1 for i in range(n)},15,15)
    constraint({i:int(f.iloc[i].cost) for i in range(n)},0,int(round(budget*10)))
    for club in f.club.unique():
        constraint({i:1 for i in range(n) if f.iloc[i].club==club},0,3)
    constraint({n+i:1 for i in range(n)},11,11)
    for pos,lo,hi in [(1,1,1),(2,3,5),(3,2,5),(4,1,3)]:
        constraint({n+i:1 for i in range(n) if f.iloc[i].position==pos},lo,hi)
    constraint({2*n+i:1 for i in range(n)},1,1)
    for i in range(n):
        constraint({n+i:1,i:-1},-np.inf,0)  # starter must be in squad
        constraint({2*n+i:1,n+i:-1},-np.inf,0)  # captain must start
        if f.iloc[i].id in locked:constraint({i:1},1,1)
    if differential_count:
        constraint({n+i:1 for i in range(n) if pd.notna(f.iloc[i].ownership) and f.iloc[i].ownership<=ownership_threshold},differential_count,np.inf)
    matrix=lil_matrix((len(rows),3*n))
    for r,entries in enumerate(rows):
        for c,value in entries.items():matrix[r,c]=value
    score=f.decision_score.to_numpy()
    objective=-np.concatenate([bench_weight*score,(1-bench_weight)*score,score])
    solution=milp(objective,integrality=np.ones(3*n),bounds=Bounds(0,1),
                  constraints=LinearConstraint(matrix.tocsc(),lower,upper),
                  options={'time_limit':45,'mip_rel_gap':0.001})
    if solution.status!=0 or solution.x is None:
        raise ValueError('No squad solved within the time/budget constraints. Reduce locks/differentials, relax filters, or increase budget.')
    x,y,c=solution.x[:n]>.5,solution.x[n:2*n]>.5,solution.x[2*n:]>.5
    f['starter']=y;f['captain']=c
    selected=f[x].copy()
    xi=selected[selected.starter]
    if (len(selected)!=15 or len(xi)!=11 or selected.captain.sum()!=1
        or selected.cost.sum()>round(budget*10) or selected.club.value_counts().max()>3
        or selected.position.value_counts().to_dict()!={1:2,2:5,3:5,4:3}
        or not set(locked).issubset(selected.id) or (c&~y).any()
        or (y&~x).any() or (xi.position==1).sum()!=1 or (xi.position==2).sum()<3
        or (xi.position==3).sum()<2 or (xi.position==4).sum()<1
        or ((xi.ownership<=ownership_threshold)&xi.ownership.notna()).sum()<differential_count):
        raise ValueError('Solver result failed squad validation.')
    selected['Role']=np.where(selected.starter,'Starting XI','Bench')
    selected.loc[selected.captain,'Role']='Captain'
    vice=selected[selected.starter&~selected.captain].sort_values(['decision_score','id'],ascending=[False,True]).iloc[0].id
    selected.loc[selected.id==vice,'Role']='Vice-captain'
    bench=selected[~selected.starter].sort_values(['decision_score','id'],ascending=[False,True])
    outfield=bench[bench.position!=1]
    for order,pid in enumerate(outfield.id,1):selected.loc[selected.id==pid,'Role']=f'Bench {order}'
    selected.loc[(~selected.starter)&(selected.position==1),'Role']='Bench GK'
    return selected.sort_values(['starter','position','decision_score'],ascending=[False,True,False]),float(solution.mip_gap)
