import copy
import itertools
from pathlib import Path
import tempfile
import unittest
import pandas as pd
import requests
from data_service import refresh, active_snapshot
from engine import SOURCE, read_json
from optimizer import candidates, select_squad, starting_xi

class Response:
    def __init__(self,data):self.data=data
    def raise_for_status(self):pass
    def json(self):return copy.deepcopy(self.data)

class FakeSession:
    def __init__(self,bootstrap,cache,fail=None):
        self.bootstrap=bootstrap;self.cache=cache;self.fail=fail;self.calls=[]
    def get(self,url,timeout):
        self.calls.append(url)
        if self.fail and self.fail in url:raise requests.ConnectionError('Simulated outage')
        if 'bootstrap-static' in url:return Response(self.bootstrap)
        if 'element-summary' in url:
            pid=url.rstrip('/').split('/')[-1]
            return Response(read_json(self.cache/f'player_{pid}.json'))
        return Response(read_json(self.cache/'fixtures.json'))

class RefreshTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.store=Path(self.tmp.name)
        self.b,self.cache,_=active_snapshot(Path(self.tmp.name)/'unused')
        self.b=copy.deepcopy(self.b);self.b['elements']=self.b['elements'][:2]
    def tearDown(self):self.tmp.cleanup()

    def test_atomic_failure_preserves_previous_snapshot(self):
        refresh(True,store=self.store,session=FakeSession(self.b,self.cache),pause=0,clock=lambda:1800000000)
        pointer=(self.store/'current.json').read_bytes()
        with self.assertRaises(requests.ConnectionError):
            refresh(True,store=self.store,session=FakeSession(self.b,self.cache,'element-summary'),pause=0,clock=lambda:1800000100)
        self.assertEqual(pointer,(self.store/'current.json').read_bytes())
        self.assertFalse(list(self.store.glob('stage-*')))
        self.assertEqual(len(active_snapshot(self.store)[0]['elements']),2)

    def test_metadata_reuses_histories_and_throttles(self):
        refresh(True,store=self.store,session=FakeSession(self.b,self.cache),pause=0,clock=lambda:1800000000)
        fake=FakeSession(self.b,self.cache)
        refresh(False,store=self.store,session=fake,pause=0,clock=lambda:1800001000)
        self.assertEqual(len(fake.calls),2)
        refresh(False,store=self.store,session=fake,pause=0,clock=lambda:1800001001)
        self.assertEqual(len(fake.calls),2)

    def test_new_completed_gw_refreshes_histories(self):
        refresh(True,store=self.store,session=FakeSession(self.b,self.cache),pause=0,clock=lambda:1800000000)
        b=copy.deepcopy(self.b)
        event=next(e for e in b['events'] if not e['finished'])
        event['finished']=True;event['data_checked']=True
        fake=FakeSession(b,self.cache)
        refresh(False,store=self.store,session=fake,pause=0,clock=lambda:1800001000)
        self.assertEqual(len(fake.calls),4)
        self.assertIn(event['id'],active_snapshot(self.store)[2]['completed'])

class OptimizerTests(unittest.TestCase):
    def test_matches_exhaustive_optimum(self):
        positions=[1]*3+[2]*5+[3]*5+[4]*3
        f=pd.DataFrame({'id':range(16),'position':positions,'club':[i%8 for i in range(16)],
                        'cost':[45+i%5 for i in range(16)],'points':[i%7 for i in range(16)]})
        feasible=[]
        for indices in itertools.combinations(range(16),15):
            g=f.iloc[list(indices)]
            if g.position.value_counts().to_dict()=={1:2,2:5,3:5,4:3} and g.cost.sum()<=1000 and g.club.value_counts().max()<=3:
                feasible.append((g.points.sum(),-g.cost.sum()))
        squad=select_squad(f)
        self.assertEqual((squad.points.sum(),-squad.cost.sum()),max(feasible))
        score,xi,captain,_=starting_xi(squad)
        self.assertEqual(len(xi),11);self.assertIn(captain,xi.id.values)
        self.assertEqual((xi.position==1).sum(),1)
        self.assertGreaterEqual((xi.position==2).sum(),3)
        self.assertEqual(score,xi.points.sum()+xi.points.max())
        with self.assertRaises(ValueError):select_squad(f,1)

    def test_double_points_prices_and_historical_club(self):
        import json
        b={'events':[{'id':1,'finished':True,'data_checked':True}],
           'elements':[{'id':9,'web_name':'Example','element_type':3,'team':99}]}
        with tempfile.TemporaryDirectory() as directory:
            cache=Path(directory)
            fixtures=[{'id':1,'event':1,'finished':True,'team_h':2,'team_a':3},
                      {'id':2,'event':1,'finished':True,'team_h':4,'team_a':2}]
            history=[{'fixture':1,'round':1,'was_home':True,'kickoff_time':'2026-01-01','value':50,'total_points':2,'minutes':90,'goals_scored':0,'assists':0},
                     {'fixture':2,'round':1,'was_home':False,'kickoff_time':'2026-01-02','value':51,'total_points':7,'minutes':90,'goals_scored':1,'assists':0}]
            (cache/'fixtures.json').write_text(json.dumps(fixtures))
            (cache/'player_9.json').write_text(json.dumps({'history':history}))
            f,skipped=candidates(b,cache,1)
            self.assertEqual(skipped,0)
            self.assertEqual(f.iloc[0]['points'],9)
            self.assertEqual(f.iloc[0]['club'],2)
            self.assertEqual(f.iloc[0]['cost'],51)
            history[1]['value']=None
            (cache/'player_9.json').write_text(json.dumps({'history':history}))
            f,skipped=candidates(b,cache,1)
            self.assertTrue(f.empty);self.assertEqual(skipped,1)

    def test_real_gw_budget_positions_and_clubs(self):
        b=read_json(SOURCE/'api_cache/bootstrap.json')
        cache=SOURCE/'api_cache'/b['events'][0]['deadline_time'][:4]
        f,_=candidates(b,cache,10)
        squad=select_squad(f)
        self.assertEqual(len(squad),15)
        self.assertLessEqual(squad.cost.sum(),1000)
        self.assertLessEqual(squad.club.value_counts().max(),3)
        self.assertEqual(squad.position.value_counts().to_dict(),{1:2,2:5,3:5,4:3})
        with self.assertRaises(ValueError):candidates(b,cache,11)

if __name__=='__main__':unittest.main()
