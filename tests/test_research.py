import unittest
import json

import numpy as np
import pandas as pd

from research import compare
from src.data_processing import ROOT
from src.features import BASE
from src.research import enrich, restore, target


class TestResearch(unittest.TestCase):
    def test_no_future_or_target_inputs(self):
        fields = BASE + ["Total assets", "Revenue", "Operating Cash Flow", "Free Cash Flow",
                         "Total liabilities", "Cash and cash equivalents", "Net Income",
                         "Retained earnings (deficit)", "Capital Expenditure", "Stock-based compensation",
                         "Dividend payments", "Total shareholders equity"]
        df = pd.DataFrame(1., index=range(5), columns=fields)
        df["ticker"] = ["A","A","A","A","B"]
        df["Sector"] = ["X","X","X","Y","X"]
        df["year"] = [2014,2015,2017,2018,2015]
        df["ROE"] = [1.,3.,4.,5.,6.]
        df["Class"], df["next_year_return"] = 1, 50.
        features = enrich(df)
        self.assertTrue({"year","ticker","Class","next_year_return"}.isdisjoint(features))
        self.assertEqual(features.delta_ROE.iloc[1], 2)
        self.assertEqual(features.rank_ROE.iloc[1], .5)
        self.assertTrue(features.delta_ROE.iloc[[0,2,3,4]].isna().all())
        df["Class"], df["next_year_return"] = 0, -90.
        df.loc[3,"ROE"] = 100.
        pd.testing.assert_frame_equal(features.drop(index=3), enrich(df.drop(index=3)))

    def test_target_transform(self):
        y = pd.Series([-100.,0.,12.,1500000.])
        years = pd.Series([2014,2014,2015,2015])
        converted, offset = target(y,years,"log")
        np.testing.assert_allclose(restore(converted,"log",offset),y)
        centered, offset = target(y,years,"center")
        self.assertEqual(offset,6.)
        self.assertEqual(centered.tolist(),[-50.,50.,-80.,80.])
        self.assertEqual(y.iloc[-1],1500000.)

    def test_selection_needs_multiple_wins(self):
        rows = []
        for i,year in enumerate([2015,2016,2017]):
            for name,score in [("Forest",.55),("one", [.90,.54,.54][i]),("steady",.56)]:
                rows.append(dict(task="direction",year=year,n=10,name=name,ba=score))
            for name,score in [("Median",100.),("tiny",99.5),("steady",98.)]:
                rows.append(dict(task="return",year=year,n=10,name=name,mae=score))
        summary, best = compare(pd.DataFrame(rows))
        self.assertEqual(best,{"direction":"steady","return":"steady"})
        self.assertFalse(summary.loc[summary.name=="tiny","passed"].item())
        with self.assertRaises(ValueError):
            compare(pd.DataFrame(rows[1:]))

    def test_export_line_endings_and_tamper(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from src.bundle import digest
        from src.research_ui import matches_export
        with TemporaryDirectory() as folder:
            f = Path(folder)/"result.csv"
            f.write_bytes(b"score\r\n0.51\r\n")
            checksum = digest(f)
            self.assertTrue(matches_export(f,checksum))
            f.write_bytes(b"score\n0.51\n")
            self.assertTrue(matches_export(f,checksum))
            f.write_bytes(b"score\n0.52\n")
            self.assertFalse(matches_export(f,checksum))

    def test_frozen_comparison(self):
        directory = ROOT/"results/study_02"
        if not (directory/"checksums.json").exists():
            self.skipTest("İkinci çalışma sonuçları kurulu değil")
        from src.research_ui import research_available
        self.assertTrue(research_available())
        folds = pd.read_csv(directory/"folds.csv")
        self.assertEqual(folds.groupby("year").n.nunique().max(),1)
        summary, choice = compare(folds)
        self.assertEqual(choice,json.loads((directory/"choice.json").read_text())["selected"])
        frozen = pd.read_csv(directory/"summary.csv")
        pd.testing.assert_frame_equal(summary,frozen,check_exact=False)
        original = pd.read_csv(ROOT/"results/model_comparison.csv")
        reference = original.query("name=='Forest' and mode=='optimized'")["mean"].item()
        self.assertAlmostEqual(summary.loc[summary.name=="Forest","ba"].item(),reference)
        p = pd.read_csv(directory/"predictions.csv",keep_default_na=False).set_index("ticker")
        self.assertTrue(p.index.is_unique)
        self.assertEqual(len(p),4392)
        self.assertTrue(p.year.eq(2018).all())
        if (ROOT/"results/predictions.csv").exists():
            old = pd.read_csv(ROOT/"results/predictions.csv",keep_default_na=False).set_index("ticker")
            np.testing.assert_allclose(p.direction_Forest,old.loc[p.index,"score"],atol=1e-10)
            np.testing.assert_allclose(p.return_Median,old.loc[p.index,"return_prediction"])
