"""Run: python -m unittest -v test_engine.py"""
import unittest
import numpy as np
from engine import (load_data, fit_model, predict, calibration_errors,
                    simulate, evaluate, weekly_history, snapshot_forecasts)
import pandas as pd

class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.bootstrap, cls.cache = load_data()
        cls.model = fit_model(cls.data)
        cls.residuals = calibration_errors(cls.data)

    def test_future_targets_do_not_change_calibration(self):
        changed=self.data.copy()
        changed.loc[changed.target_gameweek>=9,'target_points']=9999
        pd.testing.assert_frame_equal(self.residuals,calibration_errors(changed))
        for gw in [7,8]:
            changed=self.data.copy()
            changed.loc[changed.target_gameweek==gw,'target_points']+=100
            new=calibration_errors(changed)
            np.testing.assert_allclose(new.loc[new.target_gameweek==gw,'prediction'],
                                       self.residuals.loc[self.residuals.target_gameweek==gw,'prediction'])

    def test_reproduces_original_predictions(self):
        from engine import SOURCE
        original=pd.read_csv(SOURCE/'test_predictions.csv')
        evaluated=evaluate(self.data,self.model,self.residuals)
        joined=evaluated.merge(original,on=['player_id','target_gameweek'])
        self.assertEqual(len(joined),1326)
        np.testing.assert_allclose(joined.regression,joined.model_prediction,atol=1e-8)

    def test_no_recent_minutes_rule(self):
        inactive=self.data[self.data.avg_minutes_last5==0]
        np.testing.assert_equal(predict(self.model,inactive),0)

    def test_seed_and_empirical_simulation(self):
        a=simulate(4,'regular',self.residuals,seed=42)
        b=simulate(4,'regular',self.residuals,seed=42)
        np.testing.assert_array_equal(a,b)
        pool=self.residuals.loc[self.residuals.group=='regular','residual'].to_numpy()
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.all(np.min(abs((a[:100]-4)[:,None]-pool),axis=1)<1e-10))

    def test_double_fixture_aggregation(self):
        h=pd.DataFrame({'round':[1,1], 'total_points':[2,6], 'minutes':[90,80],
                        'goals_scored':[0,1], 'assists':[0,0],
                        'expected_goals':['0.1','0.6'],'expected_assists':['0','0.2']})
        w=weekly_history(h)
        self.assertEqual(w.loc[1,'total_points'],8)
        self.assertEqual(w.loc[1,'minutes'],170)

    def test_snapshot_forecasts(self):
        forecasts,target=snapshot_forecasts(self.bootstrap,self.cache,self.model)
        self.assertEqual(target,11)
        self.assertEqual(len(forecasts),667)
        self.assertFalse(forecasts.player_id.duplicated().any())
        self.assertTrue(np.isfinite(forecasts.prediction).all())

if __name__=='__main__': unittest.main()
