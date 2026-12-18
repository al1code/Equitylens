import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from streamlit.testing.v1 import AppTest
from calibrate import fit
from src.data_processing import ROOT, RUN_ID
from src.home import calibration_for, direction_archive, probability


class CalibrationTests(unittest.TestCase):
    def test_holdout_not_allowed_in_fit(self):
        with self.assertRaises(ValueError):
            fit(pd.DataFrame({"year":[2016,2017]}),2017)

    def test_probabilities_and_decisions(self):
        choice,archive,_ = direction_archive()
        meta,results = calibration_for(choice)
        boundary = probability(choice["threshold"],meta)
        p = archive.score.map(lambda value:probability(value,meta))
        np.testing.assert_allclose(probability(archive.score.to_numpy(),meta),p.to_numpy())
        self.assertTrue(p.between(0,1).all())
        np.testing.assert_array_equal(p>boundary,archive.prediction)
        self.assertAlmostEqual(brier_score_loss(archive.Class,p),results.iloc[-1].brier)
        self.assertFalse(meta["publish_return"])
        with self.assertRaises(ValueError):
            calibration_for(dict(choice,threshold=.5))

    @unittest.skipIf(RUN_ID, "Özel koşu varsayılan kalibrasyonu kullanmaz")
    def test_boundary_explanation_and_no_data(self):
        app = AppTest.from_file(str(ROOT/"app.py"),default_timeout=45).run()
        app.selectbox[0].set_value("MAT").run()
        self.assertFalse(app.exception)
        card = next(e.value for e in app.get("html") if "el-spotlight" in e.value)
        for text in ("Yatay / düşüş","%52,3","%47,7","%52,84"):
            self.assertIn(text,card)
        app.selectbox[0].set_value("ETE").run()
        self.assertFalse(app.exception)
        card = next(e.value for e in app.get("html") if "el-spotlight" in e.value)
        self.assertNotIn("el-prob-meter",card)
        self.assertIn("Tahmin üretilmiyor",card)
