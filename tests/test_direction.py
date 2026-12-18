import unittest
import pandas as pd
import numpy as np
from direction import choose
from audit_direction import check_predictions, lagged_pairs
from src.home import direction_archive, combine, timeline, STUDY
from src.data_processing import ROOT, RUN_ID


class TestDirection(unittest.TestCase):
    def test_main_only_selection(self):
        import json
        from refine import choose as refine_choice
        folder = ROOT/"results/refine"
        folds = pd.read_csv(folder/"folds.csv")
        choice, _ = refine_choice(folds)
        self.assertEqual(choice,json.loads((folder/"selection.json").read_text()))
        with self.assertRaises(ValueError):
            refine_choice(folds.assign(year=2018))

    def test_lag_requires_same_sector_and_consecutive_years(self):
        data = pd.DataFrame({"ticker":["A","A","A","A","B"],
                             "year":[2015,2016,2017,2019,2016],
                             "Sector":["X","X","Y","Y","X"]},index=[3,8,12,17,25])
        self.assertEqual(lagged_pairs(data).to_dict(),{8:3})

    def test_replay_checks_scores_even_if_direction_matches(self):
        data = pd.DataFrame({"ticker":["A","B"],"Class":[1,0],"year":2018,
                             "next_year_return":[12.,-5.]})
        scores = np.array([.48,.60])
        archive = data.assign(score=scores,prediction=[0,1])
        check_predictions(data,scores,archive.iloc[::-1],.48)
        with self.assertRaises(ValueError):
            check_predictions(data,scores,archive.assign(score=[.47,.60]),.48)
        with self.assertRaises(ValueError):
            check_predictions(data,scores,archive.assign(prediction=[1,1]),.48)

    def test_reject_incomplete_or_corrupted_search(self):
        folds = pd.read_csv(STUDY/"folds.csv")
        for bad in (folds.iloc[1:],folds[folds.name!="Growth-5"],
                    folds.assign(ba=np.nan),folds.assign(n=folds.n+folds.index)):
            with self.assertRaises(ValueError):
                choose(bad)

    def test_calendar_alignment(self):
        data = pd.DataFrame({"ticker":["A","A","A"],"year":[2015,2017,2018],
                             "next_year_return":[2.,-12.,50.],"Revenue Growth":.2,
                             "Profit Margin":.1,"ROE":.09,"PE ratio":10.})
        view = timeline(data,"A")
        self.assertEqual(view.loc[2018,"price"],-12.)
        self.assertTrue(np.isnan(view.loc[2017,"price"]))
        self.assertEqual(view.loc[2016,"price"],2.)
        self.assertTrue(np.isnan(view.loc[2016,"ROE"]))
        self.assertFalse(view.price.eq(50.).any())

    def test_selection_and_scores(self):
        choice, results, _ = direction_archive()
        folds = pd.read_csv(STUDY/"folds.csv")
        self.assertEqual(choose(folds)[0],(choice["name"],choice["threshold"]))
        with self.assertRaises(ValueError):
            choose(folds.assign(year=2018))
        base = pd.read_csv(ROOT/"results/predictions.csv",keep_default_na=False)
        joined = combine(base,choice,results.iloc[::-1])
        self.assertEqual(int(joined.Class.eq(joined.prediction).sum()),3112)
        with self.assertRaises(ValueError):
            combine(base,choice,results.assign(prediction=1-results.prediction))
        with self.assertRaises(ValueError):
            combine(base,choice,results.iloc[1:])

    @unittest.skipIf(RUN_ID, "Özel koşu varsayılan yön arşivini göstermez")
    def test_home_model_and_year(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(ROOT/"app.py"),default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.warning)
        html = "\n".join(node.value for node in app.get("html"))
        self.assertLess(html.index("el-spotlight"),html.index("el-pipeline"))
        self.assertNotIn("el-conviction-bar",html)
        self.assertIn("Skor dağılımı ve izleme listesi",[e.label for e in app.expander])
        for part in ["Extra Trees","%70,86","%55,9","Yükseliş olasılığı","AAPL · 2018","-7,05%","+88,74%"]:
            self.assertIn(part,html)
        self.assertNotIn("Skor 0,",html)
        self.assertIn("Model detayları",[e.label for e in app.expander])
        self.assertIn("0,48"," ".join(e.value for e in app.markdown))
        app.selectbox[0].set_value("MSFT").run()
        self.assertFalse(app.exception)
        self.assertIn("MSFT · 2018","\n".join(node.value for node in app.get("html")))
