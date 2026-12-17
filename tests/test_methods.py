"""Veri sürümünden bağımsız yöntem kontrolleri."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src import bundle
from src.data_processing import FINANCIAL, read_year
from src.evaluation import folds, families, search
from src.features import BASE, NumericFilter, inputs, pipeline
from src.quality import with_quality, history_for
from study import paired


class TestMethods(unittest.TestCase):
    def setUp(self):
        df = pd.DataFrame(1., index=range(4), columns=FINANCIAL)
        self.frame = df.assign(ticker=["A","A","A","B"], year=[2014,2015,2017,2016],
                               Sector="X", Class=[1,0,1,0], next_year_return=[1,-2,3,0])

    def test_independent_candidates(self):
        model, scale, settings = families()["Forest"]
        x = inputs(self.frame)
        first = pipeline(model, x, scale)
        second = pipeline(model, x, scale).set_params(model__max_depth=6)
        self.assertIsNot(first["model"], second["model"])
        self.assertEqual(first["model"].get_params(),model.get_params())
        self.assertIsNone(first["model"].max_depth)

    def test_grid_preserves_every_setting_and_actual_year(self):
        model,scale,choices = families()["Tree"]
        frame = pd.concat([self.frame]*2,ignore_index=True)
        frame["ROE"] = np.arange(len(frame))
        frame["year"] = [2014]*4 + [2017]*4
        x = inputs(frame)
        result,_,history = search(model,scale,choices,x,frame.Class,folds(frame),frame.year)
        self.assertEqual(len(history),len(choices))
        self.assertIn("val_2017",result)
        self.assertNotIn("val_2015",result)
        self.assertAlmostEqual(result["mean"],max(r["mean"] for r in history))

    def test_schema_order_and_targets(self):
        for variant in ("main","wide"):
            x = inputs(self.frame, variant)
            shuffled = self.frame.iloc[:,::-1].copy()
            shuffled["Class"] = 1-shuffled.Class
            shuffled["next_year_return"] *= 100
            pd.testing.assert_frame_equal(x,inputs(shuffled,variant))
            self.assertFalse(set(x) & {"ticker","year","Class","next_year_return"})
            duplicate = pd.concat([self.frame,self.frame[["ROE"]]],axis=1)
            with self.assertRaises(ValueError):
                inputs(duplicate,variant)
        for bad in ("2019 PRICE VAR [%]","unknown"):
            with self.assertRaises(ValueError):
                inputs(self.frame.rename(columns={"ROE":bad}), "wide")

    def test_year_boundary(self):
        self.assertEqual(len(folds(self.frame,gap=1)),2)
        for years in [[2014,2018],[2015],[2015,None],[2013,2014]]:
            with self.assertRaises(ValueError):
                folds(pd.DataFrame({"year":years}))
        with self.assertRaises(ValueError):
            folds(self.frame,-1)

    def test_validation_does_not_change_filter(self):
        data = pd.DataFrame({"kept":[1,2,3,4,5],"constant":1,"empty":np.nan})
        filt = NumericFilter().fit(data)
        expected = filt.high_.copy()
        result = filt.transform(data*1e5)
        self.assertEqual(filt.columns_,["kept"])
        self.assertAlmostEqual(result.kept.max(),4.96)
        pd.testing.assert_series_equal(expected, filt.high_)

    def test_available_features_and_roa(self):
        d = self.frame.copy()
        d.loc[0,BASE] = np.nan
        d.loc[1,"ROE"] = np.nan
        d["Total assets"] = [100,200,300,100]
        d["Net Income"] = 15
        q = with_quality(d)
        self.assertEqual(q.observed.tolist(),[0,28,29,29])
        self.assertAlmostEqual(q.computed_roa.iloc[1],.1)
        self.assertTrue(pd.isna(q.computed_roa.iloc[2]))
        self.assertTrue(pd.isna(history_for(q,"A",2017).iloc[2].ROE))
        d.loc[0,"Total assets"]=0
        self.assertTrue(pd.isna(with_quality(d).computed_roa.iloc[1]))

    def test_lag_does_not_skip_years(self):
        self.frame["ROE"] = [.1,.2,.3,.4]
        now,lag=paired(self.frame)
        self.assertEqual(now.year.tolist(),[2015])
        self.assertEqual(lag.ROE.tolist(),[.1])
        self.assertEqual(lag.Class.tolist(),[0])

    def test_raw_decisions(self):
        with TemporaryDirectory() as folder:
            file = Path(folder)/"2014_Financial_Data.csv"
            raw = self.frame.drop(columns="year").rename(columns={"ticker":"","next_year_return":"2015 PRICE VAR [%]"})
            raw[""] = ["NA","XX","YY","ZZ"]
            raw["2015 PRICE VAR [%]"] = [0,-100,-101,1200]
            raw[["",*reversed(FINANCIAL),"Sector","2015 PRICE VAR [%]","Class"]].to_csv(file,index=False)
            decisions=[]
            clean,summary,_ = read_year(2014,Path(folder),decisions)
            self.assertEqual(clean.ticker.tolist(),["NA","XX","ZZ"])
            self.assertEqual(clean.Class.tolist(),[0,0,1])
            self.assertEqual(summary["above_1000"],1)
            self.assertEqual(decisions[0].decision.tolist(),["corrected","kept","below_minus100","corrected"])

    def test_changed_or_missing_source_rejected(self):
        import restore
        with TemporaryDirectory() as folder, patch.object(restore,"RAW",Path(folder)):
            with self.assertRaises(FileNotFoundError):
                restore.prepare_raw(Path(folder)/"missing.zip")
            (Path(folder)/"2014_Financial_Data.csv").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                restore.prepare_raw(Path(folder)/"missing.zip")

    def test_changed_model_rejected(self):
        with TemporaryDirectory() as folder, patch.object(bundle,"MODELS",Path(folder)):
            import json
            for name in bundle.MODEL_FILES:
                (Path(folder)/name).write_bytes(b"version1")
            expected={name:bundle.digest(Path(folder)/name) for name in bundle.MODEL_FILES}
            (Path(folder)/"baseline_hashes.json").write_text(json.dumps(expected))
            bundle.verify_models()
            (Path(folder)/"regression_model.joblib").write_bytes(b"version2")
            with self.assertRaises(ValueError):
                bundle.verify_models()
