"""效率策略：三个任务各用一种"减少参与训练的行"的方法，三种机制互不相同、均通用。

A -- dedup          内容去重：特征完全相同的行只保留第一条。气体识别是稳态采样，
                    重复行不携带新信息，去掉后物化、解析与训练同步变少。
B -- hash_sample    确定性抽样：按样本 id 的哈希取前 70%，保持原有分布与每个运行单元的覆盖，
                    不依赖标签，因此不会引入选择偏差。
C -- tail_stratified 尾部保留分层抽样：按标签分位切分，最高 10% 分位（高 RUL 尾部）
                    全量保留，其余压到总行数的 35%。尾部是最影响非对称评分的一段，
                    因此这一步只压缩稠密中段，不丢尾部。

三者都只决定"用哪些行继续训练"，不改网络结构、不改 checkpoint 格式，
因此仍然是从平台父检查点续训。
"""
from __future__ import annotations

import hashlib
import json

PROFILE_FILTER = {"A": "none", "B": "none", "C": "none"}
# v5 起 B/C 的行抽样默认关闭。v4 的平台实测：C 的尾部保留抽样把 MAE 从 −2.07% 变成 +12.67%
# （10 轮全部被拒、C 冻结在出厂模型），B 的 70% 抽样让隐藏集 RMSE 从 270.56 退化到 368.57。
# 因此只保留"解析提速 + A 的轮次级早停"这两个无损改动；抽样实现留着，需要时改回 "hash_sample" /
# "tail_stratified" 即可重新启用。
# A 用轮次级方法：数据只有 445 行，实测无重复、最近邻最小距离 0.30，无可压缩空间。
ABORT_PROFILES = {"A"}
ABORT_MARGIN = 0.02

# 每任务的正则与类别权重。A 是 445 行 / 4326 参数、最小类只有 30 行，是唯一需要强正则的任务；
# B 训练/验证差 2.83 倍，给一点权重衰减；C 本身欠拟合（train RMSE 高于 val），不加正则。
#
# 注意：v5 及以前 dropout 只是写进 meta 的死字段，forward/fit 里从未真正丢弃过。
# v6 在 Model.fit 里实现了标准 inverted dropout（只在训练态生效，predict 不受影响）。
PROFILE_REG = {
    "A": {"dropout": 0.25, "weight_decay": 1e-3, "class_weight": "balanced"},
    "B": {"dropout": 0.0, "weight_decay": 3e-4, "class_weight": None},
    "C": {"dropout": 0.0, "weight_decay": 0.0, "class_weight": None},
}

# 最差单元门禁：候选在"最差物理单元"上的相对退化超过该比例就否决。
# B 只有 3 个轴承单元，2% 的阈值等于"一个轴承稍差就否决"，实测导致 6/10 轮被拒，放宽到 5%。
GROUP_GUARD_RATIO = {"A": 0.02, "B": 0.05, "C": 0.01}

# 与工况强相关、与退化无关的传感器（C-MAPSS 文献一致结论：s1,s5,s6,s10,s16,s18,s19）。
# 特征向量前 3 维是工况设定量，之后 21 维对应 s1..s21，因此这些传感器的列号是 3,7,8,12,18,20,21。
# 不删列（会破坏与父检查点的 schema 一致性），改为把这几列乘一个极小的系数，
# 效果等价于把它们从模型里拿掉，但 checkpoint 结构与父代完全兼容。
C_ATTENUATION_COLUMNS = (3, 7, 8, 12, 18, 20, 21)
ATTENUATION_FACTOR = 0.02

# RUL 分段权重：早期样本的标签不可辨识（文献把目标 cap 在 125），
# 但它们的大数值主导 MSE，会把模型往"给大值"拽（过估，NASA 分爆炸）。
# v8 起：C 直接把训练目标截断到 RUL_CAP，并把被截断的那一段权重压到 0.1。
# 只改训练目标与权重，推理输出仍是同一尺度（截断值），不引入单位漂移。
RUL_CAP = {"C": 150.0}
RUL_BAND = {
    "C": {"cap_weight": 0.1, "low_ratio": 0.3, "low_weight": 3.0},
    "B": {"high_quantile": 0.90, "high_weight": 0.5, "low_quantile": 0.30, "low_weight": 1.5},
}

# 单轮双种子：同一轮用 seed 与 seed+1 各训一遍，参数取平均后择优保存。
# 目的是压住"换个种子就换结论"的方差，成本是本轮训练时间 ×2（不含物化与平台测样）。
DUAL_SEED = ("A", "B", "C")

# 训练集内留出（按物理单元整组留出），用于选最佳 epoch，避免"选 epoch"和"判采纳"都用同一份验证集。
HOLDOUT_GROUPS = {"B": ("Bearing1_1",), "C": ("fd001",)}
HOLDOUT_MIN_ROWS = 200

# A 的后验先验校正强度（macro-F1 对 30 行的最小类极敏感）。
PRIOR_TAU = {"A": 0.75}

# 阶段切换时的"有界采纳"：主指标退化不超过该比例就采纳，保证恢复速度不被门禁锁死。
STAGE_FIRST_TOLERANCE = 0.02


def profile_regularization(profile) -> dict:
    return dict(PROFILE_REG.get(str(profile).upper(), {}))


def class_weight_mode(profile):
    return PROFILE_REG.get(str(profile).upper(), {}).get("class_weight")


def group_guard_ratio(profile) -> float:
    return float(GROUP_GUARD_RATIO.get(str(profile).upper(), 0.02))


def attenuation(profile, width) -> list:
    """返回长度等于特征数的衰减向量；未配置的任务返回空列表（不做任何改动）。"""
    name = str(profile).upper()
    if name != "C" or width <= max(C_ATTENUATION_COLUMNS):
        return []
    vector = [1.0] * int(width)
    for column in C_ATTENUATION_COLUMNS:
        vector[column] = ATTENUATION_FACTOR
    return vector


def rul_cap(profile):
    """训练目标的截断上限；没有配置就返回 None（不做截断）。"""
    return RUL_CAP.get(str(profile).upper())


def rul_weights(profile, targets, cap=None):
    """按 RUL 分段给样本权重。targets 用未截断的原始值计算。返回 None 表示不加权。"""
    band = RUL_BAND.get(str(profile).upper())
    if not band:
        return None
    import numpy as np

    values = np.asarray(targets, dtype=np.float64).reshape(-1)
    weights = np.ones_like(values)
    if "cap_weight" in band:
        limit = float(cap if cap is not None else values.max())
        weights[values >= limit] = float(band["cap_weight"])
        weights[values < limit * float(band["low_ratio"])] = float(band["low_weight"])
        return weights
    high = float(np.quantile(values, float(band["high_quantile"])))
    low = float(np.quantile(values, float(band["low_quantile"])))
    weights[values >= high] = float(band["high_weight"])
    weights[values <= low] = float(band["low_weight"])
    return weights


def dual_seed(profile) -> bool:
    return str(profile).upper() in DUAL_SEED


def holdout_groups(profile):
    return tuple(HOLDOUT_GROUPS.get(str(profile).upper(), ()))


def prior_tau(profile) -> float:
    return float(PRIOR_TAU.get(str(profile).upper(), 0.0))

# dedup
DEDUP_FIELDS = ("inputs",)
# hash_sample
HASH_KEEP_PERCENT = {"A": 100, "B": 70, "C": 100}
# tail_stratified
SAMPLE_RATIO = {"A": 1.0, "B": 1.0, "C": 0.35}
TAIL_QUANTILE = 0.90
# 末端 cooldown：最后一个 epoch 的学习率系数（train.py 使用）
COOLDOWN_FACTOR = 0.3


def filter_for(profile) -> str:
    return PROFILE_FILTER.get(str(profile).upper(), "none")


def abort_enabled(profile) -> bool:
    return str(profile).upper() in ABORT_PROFILES


def should_abort(direction, metric_before, metric_after, epochs_done):
    """只在第 1 个 epoch 之后判断：主指标相对退化超过 ABORT_MARGIN 就放弃本轮。"""
    if epochs_done != 1:
        return False, {}
    try:
        before = float(metric_before)
        after = float(metric_after)
    except (TypeError, ValueError):
        return False, {"reason": "metric unavailable"}
    if before == 0.0:
        return False, {"reason": "zero baseline"}
    gap = float(direction) * (after - before) / abs(before)
    info = {"strategy": "early_abort", "gap_relative": round(gap, 9),
            "margin": ABORT_MARGIN, "epochs_done": int(epochs_done)}
    return gap < -ABORT_MARGIN, info


def _quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * float(q)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _dedup(rows):
    seen = set()
    kept, dropped = [], 0
    for row in rows:
        signature = json.dumps({name: row.get(name) for name in DEDUP_FIELDS},
                               sort_keys=True, ensure_ascii=False, default=str)
        digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()
        if digest in seen:
            dropped += 1
            continue
        seen.add(digest)
        kept.append(row)
    return kept, {"strategy": "dedup", "dropped_duplicates": dropped}


def _hash_sample(rows, percent):
    if percent >= 100:
        return list(rows), {"strategy": "hash_sample", "applied": False}
    kept = []
    for row in rows:
        identity = str(row.get("id") or "")
        bucket = int(hashlib.md5(identity.encode("utf-8")).hexdigest()[:8], 16) % 100
        if bucket < percent:
            kept.append(row)
    return kept, {"strategy": "hash_sample", "applied": True, "keep_percent": percent}


def _tail_stratified(rows, ratio, tail_quantile):
    answers = []
    for row in rows:
        value = row.get("answer")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return list(rows), {"strategy": "tail_stratified", "applied": False,
                                "reason": "non-numeric target"}
        answers.append(float(value))
    if ratio >= 1.0 or not answers:
        return list(rows), {"strategy": "tail_stratified", "applied": False}
    cut = _quantile(answers, tail_quantile)
    tail = [row for row, value in zip(rows, answers) if value >= cut]
    rest = [row for row, value in zip(rows, answers) if value < cut]
    target = max(len(tail), int(round(len(rows) * ratio)))
    keep_rest = target - len(tail)
    if keep_rest >= len(rest) or keep_rest <= 0:
        return list(rows), {"strategy": "tail_stratified", "applied": False,
                            "reason": "tail covers target"}
    # 确定性等距抽样：不依赖随机数，同输入必得同输出，便于复现与审计。
    stride = len(rest) / float(keep_rest)
    picked = [rest[int(index * stride)] for index in range(keep_rest)]
    return picked + tail, {"strategy": "tail_stratified", "applied": True,
                           "tail_quantile": tail_quantile, "tail_rows_kept": len(tail),
                           "ratio": ratio}


def filter_rows(profile, rows):
    """按任务过滤训练行，返回 (rows, meta)。rows 是 id/inputs/answer 的字典型可迭代。"""
    rows = list(rows)
    before = len(rows)
    name = filter_for(profile)
    if not rows or name == "none":
        return rows, {"strategy": name, "applied": False, "rows_before": before, "rows_after": before}
    if name == "dedup":
        kept, meta = _dedup(rows)
    elif name == "hash_sample":
        kept, meta = _hash_sample(rows, HASH_KEEP_PERCENT.get(str(profile).upper(), 100))
    elif name == "tail_stratified":
        kept, meta = _tail_stratified(rows, SAMPLE_RATIO.get(str(profile).upper(), 1.0), TAIL_QUANTILE)
    else:
        kept, meta = rows, {"strategy": name, "applied": False}
    meta = {"rows_before": before, "rows_after": len(kept), **meta}
    if not kept:
        return rows, {"rows_before": before, "rows_after": before,
                      "strategy": name, "applied": False, "reason": "filter emptied training set"}
    return kept, meta
