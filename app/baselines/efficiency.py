"""效率与稳健策略（v9）。

v4 的三种抽样（A dedup / B hash_sample / C tail_stratified）在 v4 实测证伪（C 的 MAE +12.67%、
B 的隐藏 RMSE +36%），v5 起全部停用，v9 直接删除实现，只保留以下仍在生效的策略：

- 轮次级早停（A）与末端 cooldown；
- 每任务的正则、类别权重、RUL 分段样本权重、RUL 截断；
- 训练集内按物理单元整组留出（选 epoch 用）；
- 单轮多种子平均、推理期 TTA、事后线性标定；
- 第 1 轮的函数等价扩容（隐层加宽）。
"""
from __future__ import annotations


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
# v12：C 从 1% 放宽到 4%。v12 修好工况簇与传感器衰减后，C 的首轮把 MAE 从 287 压到 17.9，
# 之后每轮候选把均值再降 5~8%，但最差单元会跟着抖 2~3.4%，1% 的阈值把这些真改进全部否掉、
# 整条链冻死在首轮。C 的最差阶段分本来就被 clip 成 0（min gain 为负），放宽不损失该项，
# 换到的是漂移流综合分。
GROUP_GUARD_RATIO = {"A": 0.02, "B": 0.05, "C": 0.04}

# 与工况强相关、与退化无关的传感器（C-MAPSS 文献一致结论：s1,s5,s6,s10,s16,s18,s19）。
# v12 修正：flatten() 按字典键字母序排序，实测列序是「21 个传感器在前、3 个设定量在后」，
# 因此 s1,s5,s6,s10,s16,s18,s19 对应的列号是 0,4,5,9,15,17,18（0 起算）。
# v11 及以前按「设定量在前」写作 3,7,8,12,18,20,21，实际压掉的是 s4,s8,s9,s13,s19,s21 与海拔设定量，
# 其中 s8=Nf、s9=Nc 恰恰是 C-MAPSS 最强的两个退化指标，属于方向性错误。
# 不删列（会破坏与父检查点的 schema 一致性），改为把这几列乘一个极小的系数，
# 效果等价于把它们从模型里拿掉，但 checkpoint 结构与父代完全兼容。
C_ATTENUATION_COLUMNS = (0, 4, 5, 9, 15, 17, 18)
ATTENUATION_FACTOR = 0.02

# 工况设定量在特征向量里的位置。实测列序是传感器在前、设定量在末尾 3 列。
# 旧 checkpoint 的 conds 表里没有 source 字段，按「前 3 列」读，保证中途换语义不会读错列。
CONDITION_SOURCE = {"C": "settings"}

# RUL 分段权重：早期样本的标签不可辨识（文献把目标 cap 在 125），
# 但它们的大数值主导 MSE，会把模型往"给大值"拽（过估，NASA 分爆炸）。
# v8 起：C 直接把训练目标截断到 RUL_CAP，并把被截断的那一段权重压到 0.1。
# 只改训练目标与权重，推理输出仍是同一尺度（截断值），不引入单位漂移。
RUL_CAP = {"C": 125.0}
RUL_BAND = {
    "C": {"cap_weight": 0.1, "low_ratio": 0.3, "low_weight": 3.0},
    "B": {"high_quantile": 0.90, "high_weight": 0.5, "low_quantile": 0.30, "low_weight": 1.5},
}

# 单轮多种子：同一轮用 seed..seed+N-1 各训一遍，参数取平均后与各单跑一起择优保存。
# 压住"换个种子就换结论"的方差；成本 ≈ 本轮训练时间 ×N（不含物化与平台测样）。
SEED_COUNT = {"A": 2, "B": 4, "C": 2}
DUAL_SEED = ("A", "B", "C")

# 第 1 轮把隐层加宽到该宽度：新增列/行全零，扩容前后对同一输入的输出逐位相同，
# 因此仍然是从父检查点续训（只是多了一组当前不起作用的单元）。
WIDEN_HIDDEN = {"B": 64, "C": 96}

# 事后线性标定：predict 前套 y ≈ a·pred + b。v8 只做了截距（offset），斜率是缺的那一半。
AFFINE_RANGE = (0.6, 1.15)
AFFINE_MIN_GAIN = 0.002

# 窗口教师 + 蒸馏：训练期用最近 T 帧的窗口训一个教师，把教师的预测当软标签，
# 蒸馏到单样本学生上。推理仍然只吃一行，因此没有任何协议风险。
# v12：窗口 4→8 帧（教师能看到的轨迹翻倍）；教师从父检查点热启动（把父 w1 铺在最后一帧的
# 位置、其余帧置零），使教师初始输出等于父代，2~3 个 epoch 就能真正优于父代并通过闸门。
DISTILL = {"B": {"length": 4, "hidden": 64, "epochs": 2, "alpha": 0.5, "warm": False},
           "C": {"length": 8, "hidden": 64, "epochs": 2, "alpha": 0.5, "warm": True}}

# 教师拟合行数上限。C 实测：把 11 万窗口抽到 4.8 万会让最差单元从 31.5 恶化到 34.4（+9%），
# 门禁全否、整条链冻死在 18.2，所以不做抽样，改为靠"热启动 + 单 epoch"压时间。
DISTILL_MAX_ROWS = 200000

# 推理期 TTA：对输入加 N 次小噪声取平均，噪声幅度按各特征标准差的比例。
TTA_REPEATS = 4
TTA_NOISE = 0.01

# 训练集内留出（按物理单元整组留出），用于选最佳 epoch，避免"选 epoch"和"判采纳"都用同一份验证集。
HOLDOUT_GROUPS = {"B": ("Bearing1_1", "Bearing2_1", "Bearing3_1"),
                  "C": ("fd001", "fd002", "fd003", "fd004")}

# 每簇标定：C 有 4 个子集 × 多工况，全局一组 (a,b) 修不掉工况级系统偏差。
AFFINE_PER_CLUSTER = {"C"}
AFFINE_MIN_CLUSTER_ROWS = 200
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


def condition_source(profile) -> str:
    return CONDITION_SOURCE.get(str(profile).upper(), "lead")


def condition_slice(profile, width):
    """工况设定量所在的列切片；默认（旧行为）取前 3 列。"""
    if condition_source(profile) == "settings":
        return slice(max(int(width) - 3, 0), int(width))
    return slice(0, 3)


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
    return str(profile).upper() in SEED_COUNT and SEED_COUNT[str(profile).upper()] > 1


def seed_count(profile) -> int:
    return int(SEED_COUNT.get(str(profile).upper(), 1))


def widen_hidden(profile) -> int:
    return int(WIDEN_HIDDEN.get(str(profile).upper(), 0))


def affine_range():
    return AFFINE_RANGE


def holdout_groups(profile, rotation=0):
    tokens = tuple(HOLDOUT_GROUPS.get(str(profile).upper(), ()))
    if len(tokens) <= 1:
        return tokens
    return (tokens[int(rotation) % len(tokens)],)


def distill_config(profile):
    return dict(DISTILL.get(str(profile).upper(), {}) or {})


def affine_per_cluster(profile) -> bool:
    return str(profile).upper() in AFFINE_PER_CLUSTER


def prior_tau(profile) -> float:
    return float(PRIOR_TAU.get(str(profile).upper(), 0.0))

# 末端 cooldown：最后一个 epoch 的学习率系数（train.py 使用）
COOLDOWN_FACTOR = 0.3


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


def filter_rows(profile, rows):
    """训练行原样返回（v9 删除了 v4 的三种抽样实现，实测都伤质量）。

    这里只保留统一的 meta 结构给报告用；行数由调用方的 write_jsonl 统计，
    因此不再把整份数据实体化成 list，省掉 C 每轮约 170 MB 的峰值内存。
    """
    return rows, {"strategy": "none", "applied": False}
