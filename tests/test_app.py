import unittest
from streamlit.testing.v1 import AppTest
from src.data_processing import ROOT


class TestUI(unittest.TestCase):
    def test_pages(self):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.radio[0].options),9)
        for page in app.radio[0].options:
            app.radio[0].set_value(page).run()
            self.assertFalse(app.exception,page)
            self.assertFalse(app.error,page)
            self.assertEqual(app.title[0].value,page)

    def test_filters(self):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=45).run()
        app.radio[0].set_value("Hisse tarayıcı").run()
        app.multiselect[1].set_value(["AAPL"]).run()
        self.assertEqual(len(app.dataframe[0].value),1)
        app.number_input[0].set_value(5.0)
        app.number_input[1].set_value(1.0).run()
        self.assertTrue(app.error)

    def test_prediction_period(self):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=45).run()
        app.radio[0].set_value("Model tahmini").run()
        self.assertEqual(len(app.metric),4)
        app.sidebar.selectbox[0].set_value(2016).run()
        self.assertIn("Eğitim",app.warning[0].value)

    def open_page(self, index):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=45).run()
        app.radio[0].set_value(app.radio[0].options[index]).run()
        self.assertFalse(app.exception)
        return app

    def test_empty_profile_no_direction(self):
        for index in [3,7]:
            app=self.open_page(index)
            app.selectbox[0].set_value("ETE").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.metric),0)
            self.assertIn("Finansal veri yok",app.warning[0].value)

    def test_partial_comparison(self):
        app=self.open_page(4)
        app.multiselect[0].set_value(["AAPL","ETE"]).run()
        self.assertFalse(app.exception)
        scores=app.dataframe[0].value
        self.assertEqual(scores["Sınıf"].iloc[1],"Veri yok")
        self.assertTrue(scores["Ham skor"].isna().iloc[1])

    def test_scenario_reset(self):
        app=self.open_page(7)
        original=app.number_input[0].value
        app.number_input[0].set_value(9999.).run()
        self.assertTrue(app.warning)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertAlmostEqual(app.number_input[0].value,original)

    def test_csv_and_filter_reset(self):
        from unittest.mock import patch
        import io
        import pandas as pd
        import streamlit as st
        app=self.open_page(1)
        with patch.object(st,"download_button",wraps=st.download_button) as download:
            app.multiselect[1].set_value(["MSFT","AAPL"]).run()
            frame=pd.read_csv(io.BytesIO(download.call_args.args[1]))
            pd.testing.assert_frame_equal(frame.round(3),app.dataframe[0].value.reset_index(drop=True))
        app.number_input[0].set_value(10000.).run()
        self.assertTrue(app.info)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value),4392)

    def test_fp_fn(self):
        app=self.open_page(8)
        app.checkbox[0].check().run()
        for label,n in [("Yanlış pozitif",423),("Kaçan pozitif",1046)]:
            next(r for r in app.radio if r.label=="Hata türü").set_value(label).run()
            self.assertEqual(len(app.dataframe[-1].value),n)

    def test_source_roa_and_history_gap(self):
        import json
        app=self.open_page(2)
        self.assertEqual(app.metric[-1].value,"%16.07")
        app.selectbox[0].set_value("BGFV").run()
        trace=json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]
        self.assertEqual(trace["x"],["2014","2015","2016","2017","2018"])
        self.assertFalse(trace["connectgaps"])

    def test_missing_prediction_table(self):
        import pandas as pd
        from unittest.mock import patch
        app=self.open_page(8)
        reader=pd.read_csv
        def missing(path, *args, **kwargs):
            if str(path).endswith("predictions.csv"):
                raise FileNotFoundError("predictions.csv")
            return reader(path,*args,**kwargs)
        with patch.object(pd,"read_csv",side_effect=missing):
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(app.error)
