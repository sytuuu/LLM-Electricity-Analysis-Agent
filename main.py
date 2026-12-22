"""命令行入口，支持本地文件及校验后的 UCI 下载。"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve
from processing import (load_electricity_data, clean_electricity_data, check_data_quality,
                        generate_electricity_statistics, extract_time_features, FEATURES, KEY, Y)
from report import render, plot
from forecasting import export_predictions

URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
SHA = "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff"


def download(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("UCI 文件校验失败，请核实来源并重新下载")
    return path


def analyze(source, out, model=None, goal="定位日内高峰"):
    """CLI 与上传服务共用的处理入口。"""
    raw = load_electricity_data(source)
    quality = check_data_quality(raw)
    x = extract_time_features(clean_electricity_data(raw))
    del raw
    tables = generate_electricity_statistics(x)
    report = render(x, quality, tables, model, goal)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for k, table in dict(tables, hourly=x, forecast=x[KEY + FEATURES + [Y]].dropna()).items():
        table.to_csv(out / f"{k}.csv", index=False, float_format="%.9g")
    # pandas 将全空列的描述值表示为 NaN，转成标准 JSON null。
    import pandas as pd
    summary = pd.DataFrame(quality["summary"])
    quality["summary"] = json.loads(summary.replace([float("inf"), -float("inf")], float("nan")).to_json())
    (out / "quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    plot(x, tables, out / "load.png")
    report += export_predictions(x, out, model, goal)
    (out / "report.md").write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--model", help="本地 Qwen 模型目录")
    parser.add_argument("--goal", default="定位日内高峰")
    args = parser.parse_args()
    src = args.input or download(Path("data/uci.zip"))
    print(analyze(src, args.out, args.model, args.goal))


