"""从清洗后的完整小时生成图表与分析报告。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from processing import Y, FEATURES, weekend_test


def plot(x, tables, path):
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
    a, b, c, d, e, f = axes.flat
    fig.suptitle("Household electricity   /   Observed load and coverage", weight="bold")
    for ax, key, name in [(a, "daily", "Daily"), (b, "monthly", "Monthly")]:
        t = tables[key].groupby("period").total_kwh.mean()
        if key == "monthly":
            t = x.groupby(x.timestamp.dt.to_period("M"))[Y].mean()
        ax.plot(t.index.to_timestamp(), t, ".-", color="#156578", ms=3, lw=1)
        ax.set(title=name + " energy | complete periods only", ylabel="Mean per household (kWh)", xlabel="Period start")
        if key == "monthly":
            ax.set(title="Monthly profile | valid hours", ylabel="Mean hourly energy (kWh)")
        ax.tick_params(axis="x", labelrotation=25)
    for ax, key, labels in [(c, "hour", range(24)), (d, "weekday", "Mon Tue Wed Thu Fri Sat Sun".split())]:
        v = x.groupby(key)[Y].mean().reindex(range(len(labels)))
        colors = ["#d05a32" if h == v.idxmax() else "#177d82" for h in v.index]
        ax.bar(v.index, v, color=colors)
        step = 2 if key == "hour" else 1
        ax.set_xticks(v.index[::step], list(labels)[::step])
        ax.set(title="Mean hourly energy by " + key, ylabel="kWh", xlabel=key.capitalize())
    sns.histplot(x[Y].dropna(), bins=40, ax=e, color="#177d82")
    e.set(title="Distribution of valid readings", xlabel="Hourly energy (kWh)", ylabel="Household-hours")
    coverage = x[Y].notna().groupby(x.timestamp.dt.to_period("M")).mean()
    f.bar(coverage.index.to_timestamp(), coverage * 100, width=23, color="#365887")
    f.set(title="Valid hours within observed span", xlabel="Month", ylabel="Coverage (%)", ylim=(0, 105))
    f.tick_params(axis="x", labelrotation=25)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def render(x, q, tables, model, goal):
    from agent import focus
    hourly = x.groupby("hour")[Y].mean().dropna()
    y = x[Y]
    key = "power" if "power" in q["missing"] else Y
    t = weekend_test(tables["daily"])
    test = f"共有 {t['pairs']} 个完整户周。"
    if "p" in t:
        lo, hi = t["ci"]
        test += (f"周末减工作日的平均差为 {t['delta']:.3f} kWh/日，"
                 f"95% 置信区间 [{lo:.3f}, {hi:.3f}]，双侧 p = {t['p']:.4g}。"
                 + ("在 5% 水平下拒绝均值差为零的原假设。" if t["p"] < .05 else "没有足够证据拒绝原假设。"))
    else:
        test += "完整周不足或差值无变异，未进行推断。"
    insight = focus(x, model, goal) if model else "未启用语言模型，仅展示可复算的统计结果。"
    periods = "\n".join(f"| {k} | {len(v)} | {v.total_kwh.count()} | "
                        + (f"{v.total_kwh.mean():.3f} |" if v.total_kwh.count() else "— |")
                        for k, v in tables.items())
    rows = "\n".join(f"| {h:02d} | {v:.3f} | {int(x.loc[x.hour == h, Y].count())} |" for h, v in hourly.items())
    peaks = (f"按钟点分组的平均电量在 {hourly.idxmax():02d} 时最高（{hourly.max():.3f} kWh），"
             f"{hourly.idxmin():02d} 时最低（{hourly.min():.3f} kWh），差 {hourly.max()-hourly.min():.3f} kWh。"
             if hourly.nunique() > 1 else "没有可辨别的峰谷差异。")
    return f"""# 居民用电自动分析报告

## 数据与质量

从 {q['start']} 到 {q['end']}，共 {q['users']} 户、{q['rows']:,} 条记录。
主读数缺失或不可解析 {q['missing'][key]:,} 条，物理异常 {q['invalid'][key]} 条，重复键 {q['duplicates']} 条。
{"分钟平均有功功率求和后除以 60，每小时要求 60 个有效分钟。" if key == "power" else "按整点起始时间读取小时用电量。"}
连续索引共 {len(x):,} 户小时，其中 {y.count():,} 个有效（{y.notna().mean():.2%}），其余 {y.isna().sum()} 个留空，含边界不足整小时的情况。

## 负荷水平

有效小时合计 {y.sum():,.3f} kWh，仅代表完整小时。每户小时均值 {y.mean():.3f}，中位数 {y.median():.3f}，范围 {y.min():.3f} 至 {y.max():.3f} kWh。
{peaks} 峰谷按样本均值定义，与电价时段无关，并列取最早时刻。多户按有效户小时加权。

| 周期 | 户周期数 | 完整数 | 完整周期平均电量（kWh） |
|---|---:|---:|---:|
{periods}

月图按当月有效户小时求均值，避免把不完整月份的小计当作月总量。覆盖率以各户观测起止范围内的小时数为分母。

![日月用电、钟点与星期规律、分布及覆盖率](load.png)

## 周末与工作日

每户每个周一至周日完整周，分别取两天周末和五天工作日的日均电量，按周配对做 t 检验。{test}
同户相邻周可能相关，独立性假设有限，缺测也可能带来选择偏差。结果用于探索，不能推断因果或代表其他家庭。

## 预测准备与工具建议

仅使用时刻已知信息及过去 24 小时历史，特征与标签齐全的样本有 {len(x.dropna(subset=FEATURES+[Y])):,} 条。
{insight}

## 钟点明细

| 小时起点 | 均值（kWh） | 有效户小时 |
|---:|---:|---:|
{rows}
"""

