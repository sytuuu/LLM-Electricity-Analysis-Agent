"""每户独立拟合。对每个目标时刻只使用至少 24 小时前的读数。"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from processing import Y

H = pd.Timedelta(hours=1)
PRODUCTS = ("next24.csv", "backtest.csv", "metrics.csv", "prediction.png")


def design(s):
    """s 是含缺口的规则小时序列。任意连续 24 个目标均可一次计算。"""
    t = s.index
    past = s.shift(24)
    f = pd.DataFrame(dict(hour=t.hour, weekday=t.weekday, month=t.month,
                          lag24=past, lag48=s.shift(48), lag168=s.shift(168)), index=t)
    # 同一钟点在此前七天的均值；缺测可由提升树原生处理。
    f["hour_avg"] = pd.concat([s.shift(i*24) for i in range(1, 8)], axis=1).mean(axis=1)
    f["recent_avg"] = past.rolling(24, min_periods=12).mean()
    f["week_avg"] = past.rolling(168, min_periods=84).mean()
    return f


def fit(f, y):
    """固定超参数，不使用随机验证集或测试集调参。"""
    model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15,
                learning_rate=0.07, min_samples_leaf=35, early_stopping=False, random_state=42)
    return model.fit(f, y)


def forecast_household(s):
    """前段训练、后段逐日回测。仅在打分完成后用全部历史重训。"""
    if not s.index.equals(pd.date_range(s.index[0], periods=len(s), freq="h")):
        raise ValueError("预测需要连续、升序的小时索引")
    if len(s) < 24*35 or s.notna().sum() < 24*28:
        raise ValueError("至少需要 35 天跨度及 672 个有效小时")
    if pd.isna(s.iloc[-1]):
        s = s.iloc[:-1]  # 允许末尾一条未完成的小时
    if s.iloc[-24:].isna().any():
        raise ValueError("末尾缺少连续 24 个完整小时")
    origin = s.index[-1]+H
    targets = pd.date_range(origin, periods=24, freq="h")
    f = design(s.reindex(s.index.append(targets)))
    # 测试段为末尾约 20%，向下取整到 24 的倍数。
    split = origin - (len(s)//120)*24*H
    valid = s.notna() & (s.index >= s.index[0]+168*H)
    train = s[valid & (s.index < split)]
    if len(train) < 14*24:
        raise ValueError("训练段有效标签不足 336 小时")
    model = fit(f.loc[train.index], train)
    test = s.loc[split:]
    pred = pd.DataFrame({"actual": test, "yesterday": s.shift(24).loc[split:],
                         "model": model.predict(f.loc[test.index]).clip(0)})
    pred["origin"] = test.index[::24].repeat(24)
    pred["horizon"] = np.arange(len(test)) % 24 + 1
    both = pred.dropna()
    if len(both) < 24:
        raise ValueError("共同可评分时点不足 24 个")
    stats = dict(train_hours=len(train), split=split, test_hours=len(test), n=len(both))
    for key in ("model", "yesterday"):
        error = both[key] - both.actual
        stats[key+"_mae"] = error.abs().mean()
        stats[key+"_rmse"] = np.sqrt((error**2).mean())
    ready = s[valid]
    final = fit(f.loc[ready.index], ready)
    future = pd.DataFrame({"origin": origin, "horizon": range(1, 25),
                           "model": final.predict(f.loc[targets]).clip(0),
                           "yesterday": s.iloc[-24:].to_numpy()}, index=targets)
    return pred, future, stats


def export_predictions(x, out, model_path=None, goal="定位日内高峰"):
    """为 CLI 和网页导出结果。数据不足时保留原来的 EDA 功能。"""
    import matplotlib.pyplot as plt
    for name in PRODUCTS:
        (out/name).unlink(missing_ok=True)
    blocks, futures, scores, notes = [], [], [], []
    with threadpool_limits(limits=1):
        for uid, g in x.groupby("user_id", sort=True):
            try:
                b, u, m = forecast_household(g.set_index("timestamp")[Y])
            except ValueError as err:
                notes.append(f"{uid} 跳过预测（{err}）")
                continue
            blocks.append(b.assign(user_id=uid))
            futures.append(u.assign(user_id=uid))
            scores.append(dict(user_id=uid, **m))
    message = "\n\n## 未来 24 小时负荷预测\n\n"
    if notes:
        message += "；".join(notes)+"。\n\n"
    if not scores:
        return message
    for items, filename in [(blocks, "backtest.csv"), (futures, "next24.csv")]:
        pd.concat(items).to_csv(out/filename, index_label="timestamp", float_format="%.9g")
    pd.DataFrame(scores).to_csv(out/"metrics.csv", index=False)
    message += ("前段训练，末段按 24 小时滚动回测。误差仅在实际值和昨日同刻读数均有效时计算，单位为 kWh。\n\n"
                "| 户号 | 训练小时 | 测试起点 | 评分数 / 测试小时 | 模型 MAE | 基线 MAE | 模型 RMSE | 基线 RMSE |\n"
                "|---|---:|---|---:|---:|---:|---:|---:|\n")
    for m in scores:
        message += ("| {user_id} | {train_hours} | {split} | {n} / {test_hours} | {model_mae:.4f} | "
                    "{yesterday_mae:.4f} | {model_rmse:.4f} | {yesterday_rmse:.4f} |\n").format(**m)
    b, u = blocks[0], futures[0]
    from agent import diagnose_errors
    peak = u.model.idxmax()
    message += (f"\n以下以 {scores[0]['user_id']} 为例。最后一个完整小时之后，"
                f"从 {u.index[0]:%Y-%m-%d %H:%M} 起预测 24 小时，共 {u.model.sum():.3f} kWh。"
                f"最高值出现在 {peak:%Y-%m-%d %H:%M}，为 {u.model.max():.3f} kWh。"
                "预测区间无完整实测标签，不计入回测。\n\n![历史回测与未来负荷](prediction.png)\n")
    message += diagnose_errors(b, model_path, goal)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.6), layout="constrained")
    import matplotlib.dates as dates
    for ax, d, title in zip(axes, [b.tail(72), u], ["Backtest  /  final 72 hours", "Forecast  /  next 24 hours"]):
        for key, label, color, style in [("actual","Observed","#1b3047","-"),
                                        ("yesterday","Previous day","#c77934","--"),
                                        ("model","Gradient boosting","#008b84","-")]:
            if key in d:
                ax.plot(d.index, d[key], style, label=label, color=color, lw=2)
        ax.set(title=title, ylabel="Energy (kWh)", ylim=(0, None))
        ax.xaxis.set_major_locator(dates.HourLocator(interval=12 if len(d)>24 else 4))
        ax.xaxis.set_major_formatter(dates.DateFormatter("%m-%d\n%H:%M"))
        ax.legend(loc="upper left", ncol=3, fontsize=9)
        ax.set_ylim(top=ax.get_ylim()[1]*1.22)
    fig.savefig(out/"prediction.png", dpi=150)
    plt.close(fig)
    return message

