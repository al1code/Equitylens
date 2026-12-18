import unittest
from streamlit.testing.v1 import AppTest
from src.data_processing import ROOT


class TestUI(unittest.TestCase):
    def open_page(self, index):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
        app.radio[0].set_value(app.radio[0].options[index]).run()
        self.assertFalse(app.exception)
        return app

    def test_pages(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.radio[0].options), 4)
        for page in app.radio[0].options:
            app.radio[0].set_value(page).run()
            self.assertFalse(app.exception, page)
            self.assertFalse(app.error, page)
            self.assertEqual(app.title[0].value, page)

    def test_ml_home_screen_spotlight_and_market_regime(self):
        import json
        from src.terminal import _asset_uri
        self.assertIn("data:image/webp;base64,", _asset_uri("terminal-backdrop.webp", "image/webp"))
        self.assertIn("data:image/svg+xml;base64,", _asset_uri("candlesticks.svg", "image/svg+xml"))
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.slider), 0)
        html_blob = "\n".join(el.value for el in app.get("html"))
        self.assertIn("Stock<span>Trend</span>", html_blob)
        self.assertIn("el-pipeline", html_blob)
        self.assertIn("el-spotlight", html_blob)
        self.assertIn("el-conviction", html_blob)
        self.assertNotIn("Hep yükseliş tahmini", html_blob)
        self.assertNotIn("%69,19", html_blob)
        md_blob = "\n".join(el.value for el in app.markdown)
        self.assertIn("el-bg-stage", md_blob)
        self.assertIn("el-bg-candles", md_blob)

        app.selectbox[0].set_value("MSFT").run()
        self.assertIn("MSFT", "\n".join(el.value for el in app.get("html")))
        app.selectbox[0].set_value("ETE").run()
        self.assertIn("Tahmin üretilmiyor", "\n".join(el.value for el in app.get("html")))
        self.assertEqual(len(app.get("plotly_chart")), 1)

        explore = self.open_page(1)
        explore.segmented_control[0].set_value("Piyasa & Sektör").run()
        self.assertFalse(explore.exception)
        candlestick_trace = json.loads(explore.get("plotly_chart")[0].proto.spec)["data"][0]
        self.assertEqual(candlestick_trace["type"], "candlestick")
        lab = self.open_page(3)
        self.assertFalse(any("Dummy" in frame.value.astype(str).to_string() for frame in lab.dataframe))

    def test_filters(self):
        app = self.open_page(1)
        app.multiselect[1].set_value(["AAPL"]).run()
        self.assertEqual(len(app.dataframe[0].value), 1)
        app.number_input[0].set_value(5.0)
        app.number_input[1].set_value(1.0).run()
        self.assertTrue(app.error)

    def test_csv_and_filter_reset(self):
        from unittest.mock import patch
        import io
        import pandas as pd
        import streamlit as st
        app = self.open_page(1)
        with patch.object(st, "download_button", wraps=st.download_button) as download:
            app.multiselect[1].set_value(["MSFT", "AAPL"]).run()
            frame = pd.read_csv(io.BytesIO(download.call_args.args[1]))
            pd.testing.assert_frame_equal(frame.round(3), app.dataframe[0].value.reset_index(drop=True))
        app.number_input[0].set_value(10000.).run()
        self.assertTrue(app.info)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 4392)

    def test_source_roa_and_history_gap(self):
        import json
        app = self.open_page(1)
        app.segmented_control[0].set_value("Şirket analizi").run()
        self.assertEqual(app.metric[-1].value, "%16,07")
        app.selectbox[0].set_value("BGFV").run()
        trace = json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]
        self.assertEqual(trace["x"], ["2014", "2015", "2016", "2017", "2018"])
        self.assertFalse(trace["connectgaps"])

    def test_partial_comparison(self):
        app = self.open_page(1)
        app.segmented_control[0].set_value("Karşılaştırma").run()
        app.multiselect[0].set_value(["AAPL", "ETE"]).run()
        self.assertFalse(app.exception)
        scores = app.dataframe[0].value
        self.assertEqual(scores["Sınıf"].iloc[1], "Veri yok")
        self.assertTrue(scores["Ham skor"].isna().iloc[1])

    def test_prediction_period(self):
        app = self.open_page(2)
        self.assertEqual(len(app.metric), 4)
        app.sidebar.selectbox[0].set_value(2016).run()
        self.assertIn("Eğitim", app.warning[0].value)

    def test_empty_profile_no_direction(self):
        app = self.open_page(2)
        app.selectbox[0].set_value("ETE").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 0)
        self.assertIn("Finansal veri yok", app.warning[0].value)

    def test_scenario_reset(self):
        app = self.open_page(2)
        original = app.number_input[0].value
        app.number_input[0].set_value(9999.).run()
        self.assertTrue(app.warning)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertAlmostEqual(app.number_input[0].value, original)

    def test_fp_fn(self):
        app = self.open_page(3)
        app.checkbox[0].check().run()
        for label, n in [("Yanlış pozitif", 423), ("Kaçan pozitif", 1046)]:
            next(r for r in app.radio if r.label == "Hata türü").set_value(label).run()
            pred_df = next(df.value for df in app.dataframe if "ticker" in df.value.columns)
            self.assertEqual(len(pred_df), n)

    def test_interactive_lab_charts(self):
        lab = self.open_page(3)
        self.assertGreaterEqual(len(lab.get("plotly_chart")), 10)

    def test_missing_prediction_table(self):
        import pandas as pd
        from unittest.mock import patch
        app = self.open_page(3)
        reader = pd.read_csv
        def missing(path, *args, **kwargs):
            if str(path).endswith("predictions.csv"):
                raise FileNotFoundError("predictions.csv")
            return reader(path, *args, **kwargs)
        with patch.object(pd, "read_csv", side_effect=missing):
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(app.error)
