import json
import unittest
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from src.data_processing import OUT, TEST, MODELS, PANEL, read_year
from src.features import inputs, BASE, NumericFilter
from src.evaluation import folds


class TestProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data=pd.read_csv(PANEL,keep_default_na=False,na_values=[""])
        cls.dev=data[data.year<TEST]
        cls.test=data[data.year==TEST]
        cls.meta=json.loads((MODELS/"model_metadata.json").read_text(encoding="utf8"))
        cls.clf=joblib.load(MODELS/"classification_model.joblib")

    def test_audit(self):
        audit=pd.read_csv(OUT/"audit.csv")
        self.assertEqual(audit.rows.sum(),22077)
        self.assertEqual(audit.sign_mismatch.sum(),25)
        self.assertEqual(audit.usable.sum(),len(self.dev)+len(self.test))
        for d in [self.dev,self.test]:
            self.assertFalse(d.duplicated(["ticker","year"]).any())
            self.assertTrue((d.Class==(d.next_year_return>0)).all())
            self.assertTrue((d.next_year_return>=-100).all())
        with self.assertRaises(FileNotFoundError):
            read_year(2019,OUT)

    def test_time(self):
        for gap in [0,1]:
            for train,val in folds(self.dev,gap):
                self.assertLess(self.dev.year.iloc[train].max()+gap,self.dev.year.iloc[val].min())
        with self.assertRaises(ValueError):
            folds(self.test)

    def test_forbidden(self):
        x=inputs(self.test)
        self.assertEqual(list(x),BASE+["Sector"])
        self.assertEqual(list(self.clf.feature_names_in_),list(x))
        without=inputs(self.test.drop(columns=["Class","next_year_return","year","ticker"]))
        pd.testing.assert_frame_equal(x,without)
        self.assertFalse(np.isinf(x[BASE]).any().any())

    def test_training_only(self):
        filt=self.clf["prep"].named_transformers_["num"]["filter"]
        pd.testing.assert_series_equal(filt.low_,self.dev[BASE].quantile(.01))
        before=filt.high_.copy()
        filt.transform(self.test[BASE])
        pd.testing.assert_series_equal(before,filt.high_)
        cols=NumericFilter().fit(self.dev[["ROE","operatingCycle"]]).columns_
        self.assertEqual(cols,["ROE"])

    def test_selection(self):
        table=pd.read_csv(OUT/"model_comparison.csv")
        self.assertEqual(table.name.nunique(),7)
        best=table.loc[table["mean"].idxmax()]
        self.assertEqual(best["name"]+"_"+best["mode"],self.meta["classification"]["name"])
        np.testing.assert_allclose(table["mean"],table.filter(like="val_").mean(axis=1))
        self.assertEqual(self.clf["model"].get_params(),self.meta["classification"]["parameters"])

    def test_saved_predictions(self):
        predictions=pd.read_csv(OUT/"predictions.csv",keep_default_na=False)
        x=inputs(self.test)
        self.assertGreater(x.isna().sum().sum(),0)
        pred=self.clf.predict(x)
        np.testing.assert_array_equal(pred,predictions.prediction)
        np.testing.assert_allclose(self.clf.predict_proba(x)[:,1],predictions.score,rtol=0,atol=1e-14)
        np.testing.assert_array_equal(self.test.Class,predictions.Class)
        np.testing.assert_allclose(self.test.next_year_return,predictions.next_year_return)
        from src.evaluation import classify, regress
        metrics,_,_=classify(self.clf,x,self.test.Class)
        for name, value in metrics.items():
            if isinstance(value,float):
                self.assertAlmostEqual(value,self.meta["classification"]["test"][name])
        np.testing.assert_array_equal(self.test.ticker,predictions.ticker)
        self.assertAlmostEqual(balanced_accuracy_score(self.test.Class,pred),self.meta["classification"]["test"]["balanced_accuracy"])
        reg=joblib.load(MODELS/"regression_model.joblib")
        r=reg.predict(x)
        np.testing.assert_allclose(r,predictions.return_prediction)
        for name,value in regress(self.test.next_year_return,r).items():
            self.assertAlmostEqual(value,self.meta["regression"]["test"][name])
        cv=pd.read_csv(OUT/"regression_cv.csv")
        self.assertEqual(cv.loc[cv["mean"].idxmin(),"name"],self.meta["regression"]["cv"]["name"])
        self.assertAlmostEqual(mean_absolute_error(self.test.next_year_return,r),self.meta["regression"]["test"]["mae"])
        with self.assertRaises(ValueError):
            self.clf.predict(x.drop(columns=["ROE"]))

    def test_results(self):
        exp=pd.read_csv(OUT/"experiments.csv").set_index("experiment")
        self.assertEqual(exp.loc["group","ticker_overlap"],0)
        self.assertEqual(exp.loc["matched","n"],exp.loc["lag","n"])
        self.assertGreaterEqual(exp.loc["pca","explained"],.95)
        self.assertEqual(len(pd.read_csv(OUT/"importance.csv")),len(BASE)+1)
        for fig in ["histograms","boxes","curves","importance","residuals","correlation"]:
            self.assertGreater((OUT/"figures"/(fig+".png")).stat().st_size,1000)
