"""本地受限工具调用。模型只选动作和建议，数值由工具计算。"""
from functools import lru_cache


@lru_cache(maxsize=1)
def load_model(path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True,
        dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    return tok, model


def choose(path, question, options):
    """在 A/B 候选 token 上按条件概率选择，拒绝任意代码执行。"""
    import torch
    tok, model = load_model(path)
    prompt = question + f"\nA. {options[0]}\nB. {options[1]}\n仅回答A或B。"
    msg = [{"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        scores = model(ids).logits[0, -1, tok.convert_tokens_to_ids(["A", "B"])]
    return int(scores.argmax())


def focus(x, path, goal, select=choose):
    from processing import Y
    actions = ["按小时分析高负荷", "按星期分析用电差异"]
    i = select(path, f"分析目标是{goal}，应调用哪个统计工具？", actions)
    key = ["hour", "weekday"][i]
    means = x.groupby(key)[Y].mean().dropna()
    if len(means) < 2:
        return f"工具选择为{actions[i]}，有效分组不足。"
    peak = means.idxmax()
    label = f"{peak:02d} 时" if not i else "星期" + "一二三四五六日"[peak]
    fact = f"{label}的组均值最高，为 {means.max():.3f} kWh，组均值极差为 {means.max()-means.min():.3f} kWh。"
    options = [["对高负荷小时单列预测误差。", "比较各季节的高负荷时刻是否稳定。"],
               ["按工作日和周末分别评估误差。", "检查节假日对星期规律的影响。"]][i]
    j = select(path, f"目标是{goal}。工具结果为{fact}请选择下一步分析建议。", options)
    return f"模型选择“{actions[i]}”。{fact}建议{options[j]}"


def diagnose_errors(backtest, model_path, goal, select=choose):
    """只读回测结果，不把诊断结论用于调参。"""
    parts = ["比较晚间高峰和其余时段的预测误差", "比较周末和工作日的预测误差"]
    choice = select(model_path, f"目标是{goal}，应选择哪项回测诊断？", parts) if model_path else 0
    data = backtest.dropna(subset=["actual", "model", "yesterday"])
    if choice == 0:
        mask = (data.index.hour >= 18) & (data.index.hour < 22)
        labels = ["18 至 21 时起始的小时", "其余小时"]
    else:
        mask = data.index.weekday >= 5
        labels = ["周末", "工作日"]
    result = []
    for label, sub in zip(labels, (data[mask], data[~mask])):
        if sub.empty:
            continue
        mae = (sub.model - sub.actual).abs().mean()
        ref = (sub.yesterday - sub.actual).abs().mean()
        result.append(f"{label}（{len(sub)} 条）的模型 MAE 为 {mae:.4f} kWh，基线为 {ref:.4f} kWh")
    prefix = "模型选择的回测诊断" if model_path else "默认回测诊断"
    return f"\n### {prefix}\n\n" + "；".join(result) + "。\n"
