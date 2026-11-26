import itertools
from datetime import datetime,timezone
import unittest
import pandas as pd
from upcoming import optimize_upcoming,future_event,prediction_pool
from engine import build,snapshot_forecasts
from data_service import active_snapshot

class UpcomingTests(unittest.TestCase):
    def setUp(self):
        positions=[1]*3+[2]*5+[3]*5+[4]*3
        self.pool=pd.DataFrame({'id':range(16),'Player':[str(i) for i in range(16)],'position':positions,
           'club':[i%8 for i in range(16)],'cost':[45+i%5 for i in range(16)],
           'prediction':[float(i%7)+.2 for i in range(16)],'p20':[float(i%7)-1 for i in range(16)],
           'ownership':[5.]*16})

    def test_joint_objective_matches_exhaustive_search(self):
        squad,gap=optimize_upcoming(self.pool,risk_weight=0,bench_weight=.15)
        value=squad.loc[squad.starter,'prediction'].sum()+squad.loc[squad.captain,'prediction'].sum()+.15*squad.loc[~squad.starter,'prediction'].sum()
        best=-1e9
        for indices in itertools.combinations(range(16),15):
            g=self.pool.iloc[list(indices)]
            if g.position.value_counts().to_dict()!={1:2,2:5,3:5,4:3}:continue
            for d,m,f in itertools.product(range(3,6),range(2,6),range(1,4)):
                if d+m+f!=10:continue
                xi=pd.concat([g[g.position==pos].nlargest(num,'prediction') for pos,num in {1:1,2:d,3:m,4:f}.items()])
                score=xi.prediction.sum()+xi.prediction.max()+.15*g.loc[~g.id.isin(xi.id),'prediction'].sum()
                best=max(best,score)
        self.assertAlmostEqual(value,best,places=6)

    def test_locks_exclusions_differentials_and_budget(self):
        squad,_=optimize_upcoming(self.pool,locked=[0],excluded=[1],differential_count=2)
        self.assertIn(0,squad.id.values);self.assertNotIn(1,squad.id.values)
        self.assertEqual(len(squad),15);self.assertEqual(squad.starter.sum(),11)
        self.assertEqual(squad.captain.sum(),1);self.assertLessEqual(squad.cost.sum(),1000)
        self.assertLessEqual(squad.club.value_counts().max(),3)
        with self.assertRaises(ValueError):optimize_upcoming(self.pool,budget=1)
        with self.assertRaises(ValueError):optimize_upcoming(self.pool,locked=[0],excluded=[0])

    def test_risk_penalty_changes_choice(self):
        p=self.pool.copy();p.loc[:2,'prediction']=[10.,9.,8.];p.loc[:2,'p20']=[-10.,8.,7.]
        low,_=optimize_upcoming(p,risk_weight=0,bench_weight=.15)
        high,_=optimize_upcoming(p,risk_weight=1,bench_weight=.15)
        self.assertIn(0,low.id.values);self.assertNotIn(0,high.id.values)

    def test_missing_ownership_not_differential(self):
        p=self.pool.copy();p['ownership']=float('nan')
        with self.assertRaises(ValueError):optimize_upcoming(p,differential_count=1)

    def test_upcoming_deadline_guard(self):
        b={'events':[{'id':12,'finished':False,'deadline_time':'2026-11-27T18:30:00Z'}]}
        self.assertEqual(future_event(b,12,datetime(2026,11,26,tzinfo=timezone.utc))['id'],12)
        with self.assertRaises(ValueError):future_event(b,11,datetime(2026,11,26,tzinfo=timezone.utc))
        with self.assertRaises(ValueError):future_event(b,12,datetime(2026,11,28,tzinfo=timezone.utc))

if __name__=='__main__':unittest.main()
