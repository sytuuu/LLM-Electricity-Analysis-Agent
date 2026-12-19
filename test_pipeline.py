"""合成边界用例仅用于测试，不参与分析报告。"""
from io import BytesIO
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import urlopen
from urllib.error import HTTPError
from zipfile import ZipFile
import pandas as pd
from app import HTTPServer, Handler
from processing import (Y, FEATURES, clean_electricity_data, extract_time_features,
                        load_electricity_data, generate_electricity_statistics, weekend_test)


def sample(n=30):
    return pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=n, freq="h"),
                         "user_id": "A", Y: range(n)})


class Pipeline(unittest.TestCase):
    def test_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.csv"
            for text in ["foo,bar\n1,2", "timestamp,"+Y+"\nwrong,1",
                         "timestamp,"+Y+"\n2025-01-01 00:01,2"]:
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load_electricity_data(path)

    def test_minute(self):
        d = pd.DataFrame({"timestamp": pd.date_range("2000", periods=119, freq="min"),
                          "power": 3., "user_id": "A"})
        x = clean_electricity_data(d)
        self.assertEqual(x[Y][0], 3)
        self.assertTrue(pd.isna(x[Y][1]))

    def test_duplicate(self):
        d = sample()
        self.assertEqual(len(clean_electricity_data(pd.concat([d, d]))), 30)
        with self.assertRaises(ValueError):
            clean_electricity_data(pd.concat([d, d.assign(electricity_consumption=42)]))

    def test_gap(self):
        d = sample().drop(3)
        d.loc[4, Y] = -1
        x = extract_time_features(clean_electricity_data(d))
        self.assertTrue(x.loc[3:4, Y].isna().all())
        self.assertTrue(pd.isna(x.lag_1[5]))
        self.assertTrue(pd.isna(x.rolling_mean[24]))
        self.assertTrue(pd.isna(x.lag_24[27]))

    def test_isolation(self):
        d = sample()
        b = d.assign(user_id="B", electricity_consumption=9)
        x = extract_time_features(pd.concat([b, d.iloc[::-1]]))
        self.assertTrue(pd.isna(x.lag_1[30]))
        self.assertEqual(x.lag_24[54], 9)
        self.assertEqual(x.rolling_mean[24], 11.5)
        d.loc[24:, Y] = 999
        pd.testing.assert_frame_equal(x.loc[:24, FEATURES], extract_time_features(d).loc[:24, FEATURES])

    def test_week(self):
        t = generate_electricity_statistics(sample(169))
        self.assertEqual(weekend_test(t["daily"]), {"pairs": 1, "delta": 2016.0})
        self.assertTrue(pd.isna(t["weekly"].total_kwh[1]))

    def test_upload(self):
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}/analyze"
            try:
                with self.assertRaises(HTTPError) as err:
                    urlopen(url, b"bad")
                self.assertEqual(err.exception.code, 400)
                with urlopen(url, sample().to_csv(index=False).encode()) as res:
                    with ZipFile(BytesIO(res.read())) as z:
                        self.assertEqual(len(z.namelist()), 8)
                        self.assertTrue(z.read("load.png").startswith(b"\x89PNG"))
                        self.assertIn("报告", z.read("report.md").decode())
            finally:
                server.shutdown()
                thread.join()
