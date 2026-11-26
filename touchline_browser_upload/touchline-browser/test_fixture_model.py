import copy
from pathlib import Path
from unittest.mock import patch
import unittest
import numpy as np
import pandas as pd
from engine import load_data,player_history
from fixture_model import team_rates,context,enrich_training,build_context_model,predict,INPUTS

class FixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data,cls.bootstrap,cls.cache=load_data()
        cls.model,cls.errors,cls.evaluation=build_context_model(cls.data)

    def test_opponent_rates_exclude_future_scores(self):
        fixtures=[{'team_h':1,'team_a':2,'finished':True,'kickoff_time':f'2026-01-0{i}T12:00:00Z','team_h_score':i,'team_a_score':0} for i in range(1,6)]
        before=team_rates(fixtures,1,'2026-01-05T10:00:00Z')
        fixtures[-1]['team_h_score']=9999
        self.assertEqual(before,team_rates(fixtures,1,'2026-01-05T10:00:00Z'))
        self.assertEqual(before,(2.5,0.))

    def test_context_changes_model_prediction(self):
        row=self.evaluation[self.evaluation.avg_minutes_last5>60].iloc[[0]].copy()
        changed=row.copy()
        changed['is_home']=1-row.is_home
        changed['opponent_conceded']+=2
        changed['attacking_opportunity']+=2
        self.assertFalse(np.allclose(predict(self.model,row),predict(self.model,changed)))

    def test_future_targets_do_not_change_model_or_residuals(self):
        changed=self.data.copy();changed.loc[changed.target_gameweek>=9,'target_points']+=999
        model,errors,_=build_context_model(changed)
        np.testing.assert_allclose(predict(model,self.evaluation),self.evaluation.prediction)
        np.testing.assert_allclose(errors.residual,self.errors.residual)

    def test_price_is_prior_record_not_target_record(self):
        sample=self.data[(self.data.player_id==411)&(self.data.target_gameweek==6)]
        if sample.empty:self.skipTest('Example absent')
        normal=enrich_training(sample)
        h=player_history(self.cache,411).copy()
        h.loc[h['round']==6,'value']=9999
        with patch('fixture_model.player_history',return_value=h):
            modified=enrich_training(sample)
        np.testing.assert_allclose(normal[INPUTS],modified[INPUTS])

if __name__=='__main__':unittest.main()
