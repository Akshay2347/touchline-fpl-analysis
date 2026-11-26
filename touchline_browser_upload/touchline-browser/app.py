"""Run with: python -m streamlit run app.py"""
import html
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from engine import build, player_history, weekly_history, simulate, read_json, SOURCE, snapshot_forecasts
from data_service import active_snapshot, refresh, completed
from upcoming import prediction_pool, optimize_upcoming
from fixture_model import build_context_model, update_forecasts
import requests
import time

st.set_page_config(page_title='Touchline | FPL Lab', page_icon='⚽', layout='wide')
st.markdown('''<style>
.stApp {background:#050505;color:#f2f4f6}
h1,h2,h3 {letter-spacing:-.04em;font-weight:750}
[data-testid="stSidebar"] {background:#0c0e0d;border-right:1px solid #222}
[data-testid="stMetric"] {background:linear-gradient(135deg,#161b15,#101210);border:1px solid #293026;border-radius:16px;padding:18px}
[data-testid="stMetricValue"] {color:#b5ff39;font-variant-numeric:tabular-nums}
.stButton>button,.stDownloadButton>button {background:#111;color:#e8f4dd;border:1px solid #37452b;border-radius:10px;transition:all .2s ease}
.stButton>button:hover,.stDownloadButton>button:hover {border-color:#b5ff39;box-shadow:0 0 16px #b5ff3933;color:#b5ff39}
.stButton>button:active {transform:translateY(2px)}
.hero {border:1px solid #273420;border-radius:22px;padding:28px;background:radial-gradient(ellipse at 100% 0,#24391b 0,transparent 60%),#101310;margin:12px 0 22px}
.eyebrow {color:#b5ff39;letter-spacing:.2em;font-size:12px;font-weight:700}
.muted {color:#a9afa6;font-size:15px}
@media(max-width:650px){.hero{padding:18px}h1{font-size:2rem!important}}
@media(prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def resources():
    return build()

try:
    with st.spinner('Loading saved histories and building the experiment…'):
        data, bootstrap, cache, model, residuals, results, forecasts, target = resources()
except (ValueError, KeyError, FileNotFoundError) as exc:
    st.error(f'Cannot load project data: {exc}')
    st.stop()

# Original report stays frozen; new forecasts use separately evaluated context model.
@st.cache_resource
def fixture_resources():
    return build_context_model(data)

with st.spinner('Preparing price and opponent-aware model…'):
    context_model, context_residuals, context_evaluation = fixture_resources()
residuals = context_residuals

# Model report remains frozen; dashboard data may advance independently.
@st.cache_data
def dashboard_data(version):
    b, path, meta = active_snapshot()
    same_season = b['events'][0]['deadline_time'][:4] == str(int(data.season_start.iloc[0]))
    done = completed(b)
    next_gw = max(done, default=0) + 1
    if same_season and done and next_gw <= 38:
        predictions, next_gw = snapshot_forecasts(b, path, model)
        predictions = update_forecasts(b,path,predictions,next_gw,context_model)
    else:
        predictions = pd.DataFrame()
    if predictions.empty:
        predictions = pd.DataFrame(columns=['player_id','prediction','group'])
    return b, path, meta, predictions, next_gw

_, _, active_meta = active_snapshot()
bootstrap, cache, active_meta, forecasts, target = dashboard_data(active_meta['version'])
teams = {x['id']:x['name'] for x in bootstrap['teams']}
positions = {x['id']:x['singular_name_short'] for x in bootstrap['element_types']}
players = pd.DataFrame(bootstrap['elements'])
players['Club'] = players.team.map(teams)
players['Position'] = players.element_type.map(positions)
players['Price'] = players.now_cost / 10
players['Player'] = players.web_name
players['label'] = players.Player + ' · ' + players.Club + ' · #' + players.id.astype(str)
labels = dict(zip(players.id, players.label))
report = read_json(SOURCE / 'dataset_report.json')

st.sidebar.markdown('## ⚽ TOUCHLINE')
st.sidebar.caption('FPL ANALYTICS / AKSHAY’S LAB')
page = st.sidebar.radio('Workspace', ['Overview', 'Player lab', 'Comparison', 'Monte Carlo', 'Build my team', 'Data updates', 'Model report'])
st.sidebar.divider()
st.sidebar.caption(f"{active_meta['source']} · through GW{target-1}")
st.sidebar.caption(f"Players/fixtures checked: {active_meta['fetched_at']}\n\nHistories fetched: {active_meta['history_at']}")

@st.fragment(run_every=900)
def refresh_controls():
    enabled=st.checkbox('Auto-check every 15 minutes',value=False,key='auto_refresh')
    manual=st.button('Refresh FPL data',key='refresh_data')
    due=enabled and time.time()-st.session_state.get('last_auto_attempt',0)>=900
    if manual or due:
        st.session_state['last_auto_attempt']=time.time()
        before=active_snapshot()[2]['version']
        progress=st.progress(0.,text='Checking official FPL data…')
        try:
            message=refresh(force=manual,progress=lambda fraction,text:progress.progress(fraction,text=text))
            st.session_state['refresh_message']=message
        except (requests.RequestException,ValueError,KeyError,OSError) as exc:
            st.session_state['refresh_message']=f'Refresh failed; previous data retained. {exc}'
        finally:
            progress.empty()
        if active_snapshot()[2]['version']!=before:
            dashboard_data.clear()
            st.rerun()
    if st.session_state.get('refresh_message'):
        st.caption(st.session_state['refresh_message'])
    st.caption('Automatic checks require this browser session and the app to stay open.')

with st.sidebar:
    refresh_controls()
st.sidebar.caption('Predictions are an experiment, not transfer advice. No public hosting required.')
st.markdown(f'''<div class="hero"><div class="eyebrow">TOUCHLINE / {html.escape(page.upper())}</div>
<h1>Read the game.<br>Explore the uncertainty.</h1>
<div class="muted">Player history · regression · 10,000 simulated outcomes</div></div>''', unsafe_allow_html=True)
st.caption(f"Data through completed GW{target-1} · {active_meta['source']}. Forecasts use the frozen model; they are not retrained by refreshing.")
if active_meta['version']=='original':
    st.warning('Bundled November 20 snapshot. Use Refresh FPL data for newer data.')
elif forecasts.empty:
    st.info('No forecasts available: season mismatch, insufficient history, or end of season. History and Best XV remain available.')


def chart(fig):
    fig.update_layout(template='plotly_dark', paper_bgcolor='#050505', plot_bgcolor='#101310',
                      font=dict(family='Arial, sans-serif', color='#d5dacf'),
                      margin=dict(l=15,r=15,t=45,b=20), hovermode='x unified',
                      colorway=['#b5ff39','#b99aff','#00d5ee'], legend_title_text='')
    st.plotly_chart(fig, width='stretch')


def choose(label, key, options=None, default=None):
    ids = list(players.sort_values('Player').id) if options is None else list(options)
    if not ids:
        st.info('No players match these filters.')
        st.stop()
    index = ids.index(default) if default in ids else 0
    return st.selectbox(label, ids, index=index, format_func=lambda i: labels.get(i,str(i)), key=key)


def metrics(row):
    cols=st.columns(4)
    for c,(name,value) in zip(cols,[('Season points',int(row.total_points)),('Price',f'£{row.Price:.1f}m'),('Minutes',int(row.minutes)),('Position',row.Position)]):
        c.metric(name,value)


def history_frame(pid):
    return player_history(cache,pid)


def download(frame, filename):
    st.download_button('↓ Export CSV', frame.to_csv(index=False).encode('utf-8-sig'), filename, 'text/csv')

if page == 'Overview':
    cols=st.columns(4)
    for c,label,value in zip(cols,['Players','Training examples','Original hybrid MAE · dev','Simulations / player'],[len(players),len(data),'1.080','10,000']):
        c.metric(label,value)
    st.subheader('Find your next deep dive')
    a,b,c=st.columns([2,1,1])
    search=a.text_input('Search player',placeholder='Haaland, Bruno…')
    pos=b.selectbox('Position',['All']+list(positions.values()))
    club=c.selectbox('Club',['All']+list(teams.values()))
    view=players.copy()
    if search:
        full=view.first_name+' '+view.second_name+' '+view.web_name
        view=view[full.str.contains(search,case=False,regex=False)]
    if pos!='All': view=view[view.Position==pos]
    if club!='All': view=view[view.Club==club]
    view=view.merge(forecasts[['player_id','prediction']],left_on='id',right_on='player_id',how='left')
    view=view.rename(columns={'total_points':'Points','minutes':'Minutes','prediction':f'GW{target} snapshot estimate'})
    fields=['Player','Club','Position','Price','Points','Minutes',f'GW{target} snapshot estimate']
    st.dataframe(view[fields].sort_values('Points',ascending=False),width='stretch',hide_index=True)
    st.caption('Click a column header to sort. Missing forecasts mean insufficient complete history.')
    download(view[fields],'players.csv')
    leaders=players.nlargest(12,'total_points').sort_values('total_points')
    chart(px.bar(leaders,x='total_points',y='Player',orientation='h',title='Season points leaders',color_discrete_sequence=['#b5ff39']))

elif page == 'Player lab':
    pid=choose('Search player','profile',default=411)
    row=players[players.id==pid].iloc[0]
    metrics(row)
    h=history_frame(pid)
    if h.empty:
        st.info('No history in this snapshot.');st.stop()
    period=st.selectbox('Gameweek window',['Last 3','Last 5','Last 10','All'])
    w=weekly_history(h)
    n=40 if period=='All' else int(period.split()[-1])
    w=w[(w.index>=target-n)&(w.index<target)]
    if w.empty:
        st.info('No records in this period.');st.stop()
    st.caption('Double fixtures are summed by gameweek. Missing gameweeks are omitted, not treated as zero.')
    a,b,c=st.columns(3)
    a.metric('Average / recorded GW',f'{w.total_points.mean():.2f}')
    b.metric('Points / 90',f'{w.total_points.sum()/w.minutes.sum()*90:.2f}' if w.minutes.sum() else 'N/A')
    c.metric('Points standard deviation',f'{w.total_points.std(ddof=0):.2f}')
    chart(px.line(w.reset_index(),x='round',y='total_points',markers=True,title='Gameweek points',labels={'round':'Gameweek','total_points':'Points'}))
    chart(px.bar(w.reset_index(),x='round',y=['expected_goals','expected_assists'],barmode='group',title='Underlying attacking output'))
    st.subheader('Record against an opponent')
    opponents=sorted(h.opponent_team.unique(),key=lambda i:teams.get(i,str(i)))
    opponent=st.selectbox('Opponent',opponents,format_func=lambda i:teams.get(i,str(i)))
    matches=h[h.opponent_team==opponent].copy()
    st.caption('Available season only. Small samples do not establish an opponent-specific advantage.')
    st.dataframe(matches[['round','was_home','minutes','total_points','goals_scored','assists']],hide_index=True,width='stretch')
    if 'value' in h:
        chart(px.line(h.sort_values('round').assign(price=h.sort_values('round').value/10),x='round',y='price',title='Recorded FPL price (£m)',markers=True))
    download(h,f'player_{pid}_history.csv')

elif page == 'Comparison':
    a,b=st.columns(2)
    with a: first=choose('Player A','a',default=411)
    with b: second=choose('Player B','b',options=[i for i in players.id if i!=first])
    count=st.selectbox('Recent gameweeks',[3,5,10],index=1)
    frames=[];summaries=[]
    for pid in [first,second]:
        w=weekly_history(history_frame(pid))
        if w.empty: continue
        w=w[(w.index>=target-count)&(w.index<target)]
        if w.empty: continue
        frames.append(w.reset_index().assign(Player=labels[pid]))
        summaries.append({'Player':labels[pid],'Points':w.total_points.sum(),'Minutes':w.minutes.sum(),
            'xG':w.expected_goals.sum(),'xA':w.expected_assists.sum(),
            'Average points':w.total_points.mean(),'Points SD':w.total_points.std(ddof=0),
            'Points / 90':w.total_points.sum()/w.minutes.sum()*90 if w.minutes.sum() else np.nan})
    if not frames: st.info('No history for the selected period.');st.stop()
    combined=pd.concat(frames)
    chart(px.line(combined,x='round',y='total_points',color='Player',markers=True,title='Same period. Side by side.'))
    st.dataframe(pd.DataFrame(summaries).round(2),hide_index=True,width='stretch')
    st.caption('Lower SD means less variation, not necessarily stronger performance. Missing gameweeks are omitted.')

elif page == 'Monte Carlo':
    st.subheader('One estimate. A range of possible errors.')
    pid=choose('Player to simulate','mc',options=forecasts.player_id,default=411)
    row=forecasts[forecasts.player_id==pid].iloc[0]
    seed=st.number_input('Random seed',min_value=0,max_value=1000000,value=42)
    draws=simulate(row.prediction,row.group,residuals,seed=int(seed))
    low,high=np.quantile(draws,[.1,.9])
    a,b,c,d=st.columns(4)
    a.metric('Hybrid point estimate',f'{row.prediction:.2f}')
    b.metric('Simulated 80% range',f'{low:.1f} to {high:.1f}')
    c.metric('Estimated P(6+)',f'{(draws>=6).mean():.1%}')
    d.metric('Estimated P(10+)',f'{(draws>=10).mean():.1%}')
    chart(px.histogram(x=draws,nbins=60,histnorm='probability',labels={'x':'Simulated point-equivalent outcome','y':'Probability'},title=f'GW{target} snapshot scenario · 10,000 draws',color_discrete_sequence=['#b5ff39']))
    st.caption(f"Residual pool: {row.group} · {sum(residuals.group==row.group)} examples. Simulated mean: {draws.mean():.2f}; it can differ from the hybrid estimate because residuals need not average to zero.")
    st.warning('Experimental residual bootstrap—not a match simulator. Outcomes are continuous point equivalents and can be fractional or implausible. Probabilities are not calibrated guarantees. Zero recent minutes does not guarantee zero future points.')
    with st.expander('How this works — the three lines that matter'):
        st.code('error = actual_points - past_prediction\nsampled_errors = rng.choice(error_pool, size=10_000, replace=True)\nsimulated_points = hybrid_prediction + sampled_errors',language='python')
        st.write('Errors come from GW7 and GW8 predictions made by models trained only on earlier gameweeks. We group them by prior playing time: inactive, rotation, regular. Sampling with replacement reuses observed errors. More draws smooth the chart; they do not create more football evidence.')
    download(pd.DataFrame({'simulated_points':draws}),f'monte_carlo_{pid}.csv')

elif page == 'Model report':
    st.subheader('Show the evidence, including the limitations')
    summary=[]
    for name,g in [('All players',results)]+list(results.groupby('group')):
        summary.append({'Group':name,'Examples':len(g),
            'Baseline MAE':(g.baseline-g.target_points).abs().mean(),
            'Regression MAE':(g.regression-g.target_points).abs().mean(),
            'Hybrid MAE':(g.hybrid-g.target_points).abs().mean(),
            '80% interval coverage':g.covered80.mean(),
            'Mean interval width':(g.upper80-g.lower80).mean()})
    st.dataframe(pd.DataFrame(summary).round(3),hide_index=True,width='stretch')
    st.caption('Coverage is shown as a fraction: 0.80 = 80%. Quantile bounds use the full empirical error pool, without sampling noise.')
    bygw=[]
    for gw,g in results.groupby('target_gameweek'):
        for name in ['baseline','regression','hybrid']:
            bygw.append({'Gameweek':str(gw),'Method':name,'MAE':(g[name]-g.target_points).abs().mean()})
    chart(px.bar(pd.DataFrame(bygw),x='Gameweek',y='MAE',color='Method',barmode='group',title='Development results · lower is better'))
    st.info('Training: GW6–8. Residual estimation: forward predictions of GW7–8. Development evaluation: GW9–10. The hybrid rule was chosen after inspecting GW9–10, so these are NOT untouched test results.')
    st.write('The table above is the original experiment. Upcoming forecasts now use the separately evaluated price/opponent-aware model below. Neither has fresh independent-test validation. Current API histories can contain later corrections; missing windows and current-player selection introduce coverage bias.')
    st.subheader('Price & opponent-aware model · separate development check')
    context_report=[]
    for name,g in [('All',context_evaluation)]+list(context_evaluation.groupby('group')):
        context_report.append({'Group':name,'Rows':len(g),'Recent-average MAE':abs(g.target_points-g.avg_points_last5).mean(),
           'Context model MAE':abs(g.target_points-g.prediction).mean(),'80% interval coverage':g.covered80.mean()})
    st.dataframe(pd.DataFrame(context_report).round(3),hide_index=True,width='stretch')
    st.caption('Ridge linear regression (fixed alpha=10), trained GW6–8; development GW9–10. MC uses its own forward GW7–8 residuals. Includes last recorded prior-deadline price, home/away, last-five opponent goals for/against, position and interactions. Historical prices are approximations to exact deadline prices. Schedule metadata is retrospective; targets are not used as features. Adding context does not guarantee better results.')
    download(results,'development_evaluation.csv')


elif page == 'Build my team':
    st.subheader(f'Build my team · upcoming GW{target}')
    st.caption('V4 · Price + opponent-aware regression and Monte Carlo')
    if active_meta['version']=='original':
        st.warning('Refresh FPL data first. The bundled GW10 snapshot cannot build a current upcoming squad.');st.stop()
    if forecasts.empty:
        st.warning('No eligible forecasts. Refresh data; the model needs five complete prior gameweeks in its own season.');st.stop()
    st.write('Choose your budget and preferences. We optimize the full 15, starting XI and captain together for the upcoming gameweek—not previous results.')
    a,b,c=st.columns(3)
    budget=a.number_input('Available squad budget (£m)',min_value=60.0,max_value=150.0,value=100.0,step=.1)
    min_minutes=b.slider('Minimum recent average minutes',0,90,30,5)
    only_available=c.checkbox('Exclude flagged/doubtful players',value=True)
    a,b,c=st.columns(3)
    risk=a.slider('Downside penalty',0.0,1.0,.25,.05,help='0 = maximize regression estimates. Higher values penalize the gap between the prediction and the Monte Carlo 20th percentile.')
    differentials=b.number_input('Minimum low-owned starters',min_value=0,max_value=6,value=0,step=1)
    ownership_limit=c.slider('Low ownership means ≤ (%)',1,30,10)
    max_fdr=st.slider('Maximum official fixture difficulty',1,5,5,help='Optional candidate filter using the latest official FDR. Predictions separately model pre-deadline opponent scoring/conceding and home/away.')
    bench_weight=st.slider('Bench importance',0.0,1.0,.15,.05,help='0 prioritizes XI + captain only; higher values spend more of the budget on bench quality.')
    st.caption('Low ownership is a squad-building preference, not evidence that a player will score more. Increase low-owned starters to explore a more unusual team.')
    try:
        @st.cache_data
        def upcoming_pool(version, minimum, availability, fdr_limit):
            p,e,omissions=prediction_pool(bootstrap,cache,forecasts,residuals,target,minimum,availability)
            if not p.empty:
                mask=p.fdr.le(fdr_limit) if fdr_limit<5 else pd.Series(True,index=p.index)
                omissions['Official FDR filter']=int((~mask).sum())
                p=p[mask].copy()
            return p,e,omissions
        pool,event,omitted=upcoming_pool(active_meta['version'],min_minutes,only_available,max_fdr)
        # Recheck the deadline even if the candidate pool was cached earlier.
        from upcoming import future_event
        future_event(bootstrap,target)
    except ValueError as exc:
        st.error(str(exc));st.stop()
    if pool.empty:
        st.warning('No eligible players. Relax the filters.');st.stop()
    st.caption(f"GW{event['id']} deadline: {event['deadline_time']} · Player information: {active_meta['fetched_at']}")
    a,b=st.columns(2)
    eligible=list(pool.sort_values('Player').id)
    locked=a.multiselect('Keep these players in the 15',eligible,format_func=lambda i:labels[i])
    excluded=b.multiselect('Exclude these players',eligible,format_func=lambda i:labels[i])
    st.info('This builds a fresh squad within your entered budget. It does not know your current team, selling prices, free transfers or transfer-hit costs. Locks keep players in the squad, not necessarily the XI.')
    try:
        @st.cache_data
        def solve_team(version, minimum, availability, fdr_limit, money, risk_penalty, bench, diffs, own, keep, avoid):
            p,_,_=upcoming_pool(version,minimum,availability,fdr_limit)
            return optimize_upcoming(p,money,risk_penalty,bench,diffs,own,keep,avoid)
        with st.spinner('Selecting your 15, XI and captain from model estimates…'):
            squad,gap=solve_team(active_meta['version'],min_minutes,only_available,max_fdr,budget,risk,bench_weight,
                                 int(differentials),ownership_limit,tuple(locked),tuple(excluded))
    except ValueError as exc:
        st.error(str(exc));st.stop()
    xi=squad[squad.starter]
    captain=squad[squad.captain].iloc[0]
    formation='-'.join(str(int((xi.position==pos).sum())) for pos in [2,3,4])
    a,b,c,d=st.columns(4)
    a.metric('Squad cost',f'£{squad.cost.sum()/10:.1f}m')
    b.metric('XI + captain estimate',f'{xi.prediction.sum()+captain.prediction:.1f}')
    c.metric('Formation',formation)
    d.metric('Low-owned starters',int(((xi.ownership<=ownership_limit)&xi.ownership.notna()).sum()))
    st.caption(f'Captain: {captain.Player} · Solver relative gap: {gap:.3%} (tolerance 0.1%). This solves the stated model objective, not real future points.')
    display=squad.copy()
    display['Position']=display.position.map(positions)
    display['Club']=display.club.map(teams)
    display['Price (£m)']=display.cost/10
    display['P(6+) %']=display.p6*100
    display['Predicted pts / £m']=display.prediction/(display.cost/10)
    display['Why selected']=display.apply(lambda r:f"Recent {r.recent_points:.1f} pts / {r.recent_minutes:.0f} min; estimate {r.prediction:.2f}; decision score {r.decision_score:.2f}",axis=1)
    rename={'prediction':'Predicted points','ownership':'Ownership %','fixture':'Next fixture','p10':'MC 10th percentile','p90':'MC 90th percentile','decision_score':'Decision score'}
    display=display.rename(columns=rename)
    fields=['Player','Position','Club','Role','Price (£m)','Predicted pts / £m','Next fixture','fdr','opponent_scored','opponent_conceded','Predicted points','MC 10th percentile','MC 90th percentile','P(6+) %','Ownership %','Decision score','Why selected']
    st.dataframe(display[fields].round(2),hide_index=True,width='stretch')
    pitch=xi.copy()
    pitch['x']=(pitch.groupby('position').cumcount()+1)/(pitch.groupby('position').id.transform('size')+1)
    pitch['label']=pitch.Player+' · '+pitch.prediction.round(1).astype(str)
    pitch.loc[pitch.captain,'label']+=' (C)'
    fig=px.scatter(pitch,x='x',y='position',text='label',color_discrete_sequence=['#b5ff39'],title=f'Your model-selected GW{target} XI')
    fig.update_traces(marker=dict(size=24),textposition='top center')
    fig.update_xaxes(visible=False,range=[0,1]);fig.update_yaxes(visible=False,range=[.5,4.6]);chart(fig)
    download(display[fields].round(3),f'upcoming_gw{target}_squad.csv')
    with st.expander('Compare alternatives / make your own picks'):
        view=pool.copy()
        view['Club']=view.club.map(teams);view['Position']=view.position.map(positions);view['Price (£m)']=view.cost/10
        st.dataframe(view[['Player','Position','Club','Price (£m)','prediction','p20','p80','ownership','fixture','recent_points','recent_minutes','recent_xg','recent_xa']].sort_values('prediction',ascending=False).round(2),hide_index=True,width='stretch')
    with st.expander('How regression and Monte Carlo affect this team'):
        st.write('Regularized linear regression supplies estimates using recent performance, price, position, home/away and opponent scoring/conceding rates before the deadline. We sample 10,000 historical errors per player, grouped by previous playing time, to estimate uncertainty. Decision score = prediction − downside penalty × max(0, prediction − simulated 20th percentile).')
        st.write('The optimizer maximizes starter decision scores + captain decision score + bench importance × bench decision scores. It enforces budget, 2 GK/5 DEF/5 MID/3 FWD, max 3 per club, legal XI, locks/exclusions and your minimum low-owned starter count. The downside setting is a preference, not a learned probability of success.')
        st.write('Opponent difficulty affects predictions through the opponent’s last five scoring/conceding rates, home/away and position interactions. Historical features use only matches ending conservatively before each deadline. The official FDR slider is an additional current candidate filter; official historical FDR snapshots are unavailable, so we do not train past predictions with today’s ratings. Current price is both a model feature and a hard squad-budget cost. Price is predictive context, not a causal points bonus. Blank/double fixtures remain excluded. Availability is a filter, not an injury forecast; unknown ownership does not count as low-owned.')
        st.write('Individual intervals and P(6+) are experimental and uncalibrated. Player outcomes are correlated, so this page does not claim a team-level probability or interval. Captain-adjusted estimate is an arithmetic sum, with no bench/autosub/chip/transfer-hit contribution. Bench order and vice-captain follow decision scores.')
    st.caption(f'Eligible: {len(pool)} · Exclusions: {omitted}')
    st.warning('The model has only a few training gameweeks and has not been independently validated for this upcoming week. Use the estimates to compare choices, not as a guarantee or proof of an advantage over other managers.')

elif page == 'Data updates':
    st.subheader('Fresh data, preserved experiments')
    st.write('Use Refresh FPL data in the sidebar. The first refresh fetches every player history and can take several minutes. Wait for completion before closing the app.')
    st.write('Optional automatic checks run every 15 minutes while this browser session is open. They refresh player information and fixtures; histories are downloaded after a new data-checked gameweek, a player-list/season change, or six hours. The manual button forces a full update, with a 60-second duplicate-click guard.')
    st.write('Updates are saved as complete snapshots. Failed updates retain the previous snapshot. The original training CSV, model experiment and GW9–10 evaluation are never overwritten. The latest two successful refresh snapshots are retained.')
    st.json({k:v for k,v in active_meta.items() if k not in ['history_timestamp','version']})
    st.subheader('Player availability & FPL notes')
    availability=players.copy()
    status=availability.get('status',pd.Series('a',index=availability.index))
    news=availability.get('news',pd.Series('',index=availability.index)).fillna('')
    availability=availability[(status!='a')|news.str.strip().ne('')]
    columns=[c for c in ['Player','Club','status','chance_of_playing_next_round','news','news_added'] if c in availability]
    st.dataframe(availability[columns],hide_index=True,width='stretch')
    st.caption('Official FPL availability notes, not a general news feed. Blank chances mean unknown, not 0%. No guarantee of immediate injury updates.')
