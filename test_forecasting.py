"""V2 时间边界、回测及真实 HTTP 路径。合成数据仅用于断言。"""
import unittest
import tempfile
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from threading import Thread
from urllib.request import urlopen
from unittest.mock import patch
import numpy as np
import pandas as pd
from agent import diagnose_errors
from app import Handler, HTTPServer
from forecasting import forecast_household, design, export_predictions
from processing import Y


def series():
    t = pd.date_range("2025-01-01", periods=24*60, freq="h")
    return pd.Series(1 + (t.hour > 17).astype(float) + 0.2*(t.weekday >= 5), index=t, name=Y)


class ForecastTests(unittest.TestCase):
    def test_features_stop_before_origin(self):
        s = series()
        altered = s.copy()
        altered.iloc[-24:] = 999
        pd.testing.assert_frame_equal(design(s).tail(24), design(altered).tail(24))

    def test_no_test_labels_in_training(self):
        s = series()
        b, future, m = forecast_household(s)
        self.assertEqual(len(future), 24)
        self.assertEqual(future.index[0], s.index[-1] + pd.Timedelta(hours=1))
        self.assertTrue((future.model >= 0).all())
        np.testing.assert_array_equal(future.yesterday, s.tail(24))
        s.loc[m["split"]:] = 99
        changed, _, _ = forecast_household(s)
        np.testing.assert_allclose(changed.model.head(24), b.model.head(24))

    def test_shared_rows(self):
        s = series()
        s.iloc[-49] = np.nan
        b, _, m = forecast_household(s)
        self.assertEqual(m["n"], len(b)-2)
        self.assertAlmostEqual(m["model_mae"], (b.dropna().actual-b.dropna().model).abs().mean())
        self.assertIn("周末", diagnose_errors(b, "fake", "", lambda *a: 1))

    def test_boundaries(self):
        s = series()
        with self.assertRaises(ValueError):
            forecast_household(s.drop(s.index[5]))
        s.iloc[-1] = np.nan
        self.assertEqual(forecast_household(s)[1].index[0], s.index[-1])
        s.iloc[-2] = np.nan
        with self.assertRaises(ValueError):
            forecast_household(s)

    def test_household_isolation_and_short_series(self):
        d = series().rename_axis("timestamp").reset_index()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            combined = pd.concat([d.assign(user_id="A"), d.assign(user_id="B", electricity_consumption=9.)])
            export_predictions(combined, out)
            pred = pd.read_csv(out/"next24.csv")
            self.assertEqual(len(pred), 48)
            np.testing.assert_allclose(pred.loc[pred.user_id=="B", "model"], 9)
            self.assertLess(pred.loc[pred.user_id=="A", "model"].max(), 3)
            self.assertIn("跳过预测", export_predictions(combined.head(30), out))
            self.assertFalse((out/"next24.csv").exists())

    @patch.dict("os.environ", {"LOCAL_MODEL": ""})
    def test_upload_predictions(self):
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                csv = series().rename_axis("timestamp").to_csv().encode()
                with urlopen(f"http://127.0.0.1:{server.server_port}/analyze", csv, timeout=60) as response:
                    with ZipFile(BytesIO(response.read())) as z:
                        self.assertEqual(len(pd.read_csv(z.open("next24.csv"))), 24)
                        self.assertTrue(z.read("prediction.png").startswith(b"\x89PNG"))
                        self.assertIn("回测", z.read("report.md").decode())
            finally:
                server.shutdown()
                thread.join()
