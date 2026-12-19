"""读取分钟功率或整点电量，输出每户连续的小时索引。"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

KEY = ["user_id", "timestamp"]
Y = "electricity_consumption"
FEATURES = ["hour", "day", "weekday", "month", "is_weekend", "season",
            "lag_1", "lag_24", "rolling_mean", "rolling_std"]


def load_electricity_data(path):
    """支持 UCI 分号文件、其单文件 ZIP 和标准小时 CSV。"""
    path = Path(path)
    header = pd.read_csv(path, nrows=0, sep=";").columns
    minute = "Global_active_power" in header
    cols = (["Date", "Time", "Global_active_power", "Voltage", "Global_intensity",
             "user_id"] if minute else KEY + [Y, "voltage", "current"])
    df = pd.read_csv(path, sep=";" if minute else ",", dtype={"user_id": "string"},
                     na_values=["?"], usecols=lambda c: c in cols)
    required = cols[:3] if minute else ["timestamp", Y]
    if df.empty or not set(required).issubset(df):
        raise ValueError(f"空文件或缺少字段，要求 {required}")
    if minute:
        df = df.rename(columns={"Global_active_power": "power", "Voltage": "voltage",
                                "Global_intensity": "current"})
        stamp = df.pop("Date") + " " + df.pop("Time")
        fmt = "%d/%m/%Y %H:%M:%S"
    else:
        stamp, fmt = df.pop("timestamp"), "ISO8601"
    ts = pd.to_datetime(stamp, format=fmt, errors="coerce")
    if ts.isna().any() or ts.dt.tz is not None or not ts.eq(ts.dt.floor("min" if minute else "h")).all():
        raise ValueError("时间无效，请使用无时区的分钟或整点时间")
    df["timestamp"] = ts
    if "user_id" not in df:
        df["user_id"] = "H001"
    ids = df.user_id.astype("string").str.strip()
    if not ids.str.fullmatch(r"[\w][\w.-]{0,63}", na=False).all():
        raise ValueError("户号为空或含非法字符")
    df["user_id"] = ids.astype("category")
    for c in df.columns.difference(KEY):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


def detect_anomalies(df):
    """无回馈用电场景下的物理约束，缺失单独统计。"""
    x = df.drop(columns=KEY)
    mask = ((x < 0) | ~np.isfinite(x)) & x.notna()
    if "voltage" in x:
        mask["voltage"] |= x.voltage.eq(0)
    return mask


def check_data_quality(df):
    """保留清洗前的字段统计。"""
    return dict(rows=len(df), users=df.user_id.nunique(),
                start=str(df.timestamp.min()), end=str(df.timestamp.max()),
                duplicates=int(df.duplicated(KEY).sum()),
                missing=df.isna().sum().to_dict(),
                invalid=detect_anomalies(df).sum().to_dict(),
                summary=df.describe(include="number").to_dict())


def clean_electricity_data(df):
    """相同记录去重，冲突拒绝。仅完整小时可作标签。"""
    df = df.drop_duplicates().sort_values(KEY).copy()
    if df.duplicated(KEY).any():
        raise ValueError("同一户同一时刻存在冲突读数")
    bad = detect_anomalies(df)
    for c in bad:
        df.loc[bad[c], c] = np.nan
    value = "power" if "power" in df else Y
    expected = 60 if value == "power" else 1
    groups = df.groupby("user_id", observed=True)
    spans = groups.timestamp.agg(["min", "max"])
    if len(spans) > 1000 or ((spans["max"] - spans["min"]) / pd.Timedelta(hours=1) + 2).sum() > 3000000:
        raise ValueError("展开范围过大，请分户或分期处理")
    frames = []
    for uid, g in groups:
        r = g.drop(columns="user_id").set_index("timestamp").resample("h")
        out = r.mean().where(r.count().eq(expected))
        out["valid_samples"] = r.count()[value]
        if value == "power":
            out[Y] = r.power.sum(min_count=60) / 60
        out["user_id"] = uid
        frames.append(out.reset_index())
    result = pd.concat(frames, ignore_index=True)
    if not result[Y].notna().any():
        raise ValueError("没有完整有效小时")
    return result


def extract_time_features(df):
    """目标是 t 小时电量，统计窗口严格止于 t-1。"""
    x = df.sort_values(KEY).reset_index(drop=True)
    g = x.groupby("user_id")
    if g.timestamp.diff().dropna().ne(pd.Timedelta(hours=1)).any():
        raise ValueError("请先补齐小时索引")
    dt = x.timestamp.dt
    x["hour"], x["day"], x["weekday"], x["month"] = dt.hour, dt.day, dt.weekday, dt.month
    x["is_weekend"] = (x.weekday >= 5).astype(int)
    x["season"] = dt.month % 12 // 3
    x["lag_1"], x["lag_24"] = g[Y].shift(1), g[Y].shift(24)
    history = x.groupby("user_id").lag_1
    for fn in ("mean", "std"):
        x["rolling_" + fn] = history.transform(lambda s: getattr(s.rolling(24), fn)())
    return x


def generate_electricity_statistics(x):
    """总量只统计完整自然周期，保留可用小时数和观测小计。"""
    tables = {}
    for name, freq in [("daily", "D"), ("weekly", "W-SUN"), ("monthly", "M")]:
        period = x.timestamp.dt.to_period(freq).rename("period")
        t = x.groupby(["user_id", period])[Y].agg(["count", "sum", "mean", "max", "min"]).reset_index()
        t["expected"] = t.period.dt.days_in_month * 24 if freq == "M" else (168 if freq == "W-SUN" else 24)
        t["total_kwh"] = t["sum"].where(t["count"] == t.expected)
        tables[name] = t.rename(columns={"sum": "observed_kwh"})
    return tables


def weekend_test(daily):
    """每户每个完整周构造一对日均值，对周差进行双侧 t 检验。"""
    d = daily.dropna(subset=["total_kwh"]).copy()
    d["week"] = d.period.dt.asfreq("W-SUN")
    d["weekend"] = d.period.dt.dayofweek >= 5
    d = d[d.groupby(["user_id", "week"]).period.transform("size") == 7]
    if d.empty:
        return {"pairs": 0}
    paired = d.groupby(["user_id", "week", "weekend"]).total_kwh.mean().unstack()
    delta = paired[True] - paired[False]
    result = {"pairs": len(delta), "delta": float(delta.mean())}
    if len(delta) >= 2 and delta.std() > 1e-12:
        test = ttest_1samp(delta, 0)
        result.update(p=float(test.pvalue), ci=list(test.confidence_interval()))
    return result
