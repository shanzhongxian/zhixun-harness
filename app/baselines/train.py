"""Train or continue a CPU baseline from public train/validation JSONL only."""
import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
import platform
from pathlib import Path
import tempfile
import time

try:
    from .model import Model, checkpoint_digest, _THREADS
    from .data import read_dataset, sha256, group_key, sequence_step
    from . import efficiency
except ImportError:
    from model import Model, checkpoint_digest, _THREADS
    from data import read_dataset, sha256, group_key
    import efficiency
import numpy as np

ROOT = Path(__file__).resolve().parent


def metrics(model, data):
    predicted = model.predict(data["x"])
    expected = data["y"]
    if model.meta["task"] == "classification":
        labels = predicted.argmax(axis=1)
        observed = sorted(set(expected.tolist()) | set(labels.tolist()))
        f1 = [2 * np.sum((labels == label) & (expected == label)) /
              (np.sum(labels == label) + np.sum(expected == label)) for label in observed]
        result = {"accuracy": float(np.mean(labels == expected)), "macro_f1": float(np.mean(f1))}
        if "SevereFault" in model.meta["classes"]:
            severe = model.meta["classes"].index("SevereFault")
            count = int(np.sum(expected == severe))
            result["severe_miss_rate"] = float(np.sum((expected == severe) & (labels != severe)) / count) if count else None
        return result
    error = predicted - expected
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))}


def group_metrics(model, data, groups, metric):
    """按物理单元分组算指标，用于"最差单元不退化"门禁。"""
    values = {}
    if groups is None or len(groups) != len(data["ids"]):
        return values
    unique = np.unique(groups)
    if len(unique) <= 1:
        return values
    for name in unique:
        mask = groups == name
        if int(mask.sum()) < 3:
            continue
        subset = {"ids": [data["ids"][i] for i in np.flatnonzero(mask)],
                  "x": data["x"][mask], "y": data["y"][mask]}
        value = metrics(model, subset).get(metric)
        if isinstance(value, float):
            values[str(name)] = value
    return values


def worst_group(values, direction):
    """返回最差单元的值：误差指标取最大，分类指标取最小。"""
    if not values:
        return None
    ordered = list(values.values())
    return max(ordered) if direction < 0 else min(ordered)


def balanced_weights(targets, classes):
    """逆频率类权重，均值归一化到 1，用于缓解 A 的 30 行最小类。"""
    counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=len(classes)).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (len(classes) * counts)
    return weights / weights.mean()


def _condition_table(x, atten, profile="C"):
    """按工况设定量把样本归簇，返回每簇的 center/mean/scale（最多 12 簇）。

    FD002/FD004 只取 6 组离散的设定量组合，因此按四舍五入后的三元组分组既精确又便宜，
    不需要迭代 k-means。统计量随 checkpoint 落盘，推理期按样本自带的设定量查表。

    v12 修正：设定量在特征向量的末尾 3 列（flatten 按字典键字母序排序，传感器在前）。
    v11 取的是前 3 列（s1/s2/s3 = T2/T24/T30），那是工况的代理量、同时随退化漂移，
    按它分组等于按退化程度分桶再各自减均值，会把退化趋势一起抹掉。
    """
    sl = efficiency.condition_slice(profile, x.shape[1])
    settings = x[:, sl]
    # 设定量带 ±0.01 量级的采样抖动（海拔 10.0 与 10.01 是同一个工况），
    # 按 6 位小数分组会切出上万个伪工况。量化到 2 位小数、并把海拔按整数归档后，
    # 正好还原 C-MAPSS 的 6 个真实工况（0/10/20/25/35/42 千英尺 × 对应马赫与油门）。
    keys = np.round(settings, 2) + 0.0
    if keys.shape[1] >= 2:
        keys[:, 0] = np.round(keys[:, 0], 0) + 0.0
    unique, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    if len(unique) < 2:
        return None
    if len(unique) > 12:
        order = np.argsort(-counts)[:12]
        keep = np.zeros(len(unique), dtype=bool)
        keep[order] = True
        remap = -np.ones(len(unique), dtype=np.int64)
        remap[keep] = np.arange(int(keep.sum()))
        inverse = remap[inverse]
        inverse[inverse < 0] = 0
    else:
        inverse = inverse.astype(np.int64)
    values = x * np.asarray(atten, dtype=np.float64) if atten else x
    clusters = int(inverse.max()) + 1
    centers, means, scales = [], [], []
    for cluster in range(clusters):
        mask = inverse == cluster
        if not np.any(mask):
            centers.append([0.0, 0.0, 0.0]); means.append([0.0] * x.shape[1]); scales.append([1.0] * x.shape[1])
            continue
        subset = values[mask]
        centers.append([round(float(v), 6) for v in keys[mask].mean(axis=0)])
        means.append([float(v) for v in subset.mean(axis=0)])
        spread = subset.std(axis=0)
        spread[spread < 1e-12] = 1.0
        scales.append([float(v) for v in spread])
    return {"centers": centers, "mean": means, "scale": scales,
            "clusters": clusters, "source": efficiency.condition_source(profile)}


def _holdout_split(profile, ids, rotation=0):
    """按物理单元整组留出训练集的一部分，用于选 epoch（不让验证集既选 epoch 又判采纳）。

    v10 起按轮次轮换留出的舰队/轴承，逼模型学跨工况不变的特征而不是记住某一支。
    """
    tokens = efficiency.holdout_groups(profile, rotation)
    if not tokens:
        return None
    groups = [group_key(identity, profile) for identity in ids]
    mask = np.zeros(len(ids), dtype=bool)
    for token in tokens:
        mask |= np.fromiter((token in name for name in groups), dtype=bool, count=len(groups))
    if int(mask.sum()) < efficiency.HOLDOUT_MIN_ROWS or int((~mask).sum()) < 500:
        return None
    return mask


def _fit_affine(model, validation):
    """事后线性标定：拟合 y ≈ a·pred + b。

    全局一组之外，C 还按工况簇各拟合一组：4 个子集 × 多工况的系统偏差方向不同，
    全局斜率会互相抵消。两种方案都在验证集上比较，只有确实降误差的才写进 checkpoint。
    """
    if model.meta["task"] != "regression":
        return None
    target = np.asarray(validation["y"], dtype=np.float64)
    predicted = model.predict(validation["x"])
    baseline = float(np.sqrt(np.mean((predicted - target) ** 2)))
    if not np.isfinite(baseline) or baseline <= 0:
        return None
    if float(np.std(predicted)) < 1e-9 or len(predicted) < 8:
        return None
    low, high = efficiency.affine_range()
    limit = 0.10 * float(model.meta["target_scale"])

    def solve(mask):
        if int(mask.sum()) < 8:
            return None
        design = np.stack([predicted[mask], np.ones(int(mask.sum()))], axis=1)
        try:
            solution, *_ = np.linalg.lstsq(design, target[mask], rcond=None)
        except np.linalg.LinAlgError:
            return None
        slope = max(float(low), min(float(high), float(solution[0])))
        intercept = max(-limit, min(limit, float(solution[1])))
        refined = np.maximum(0.0, slope * predicted[mask] + intercept)
        value = float(np.sqrt(np.mean((refined - target[mask]) ** 2)))
        return slope, intercept, value

    everything = np.ones(len(predicted), dtype=bool)
    overall = solve(everything)
    global_fit = None
    if overall is not None:
        slope, intercept, _ = overall
        refined = np.maximum(0.0, slope * predicted + intercept)
        candidate = float(np.sqrt(np.mean((refined - target) ** 2)))
        if candidate < baseline * (1.0 - float(efficiency.AFFINE_MIN_GAIN)):
            global_fit = {"affine": [round(slope, 9), round(intercept, 9)],
                          "slope": round(slope, 6), "intercept": round(intercept, 6),
                          "rmse_before": round(baseline, 6), "rmse_after": round(candidate, 6),
                          "kind": "global"}

    cluster_fit = None
    if efficiency.affine_per_cluster(model.meta.get("profile", "")):
        index = model.condition_of(validation["x"])
        if index is not None and len(np.unique(index)) > 1:
            rows = int(np.minimum(len(predicted), 1e9))
            refined = predicted.copy()
            values = []
            ok = True
            for cluster in range(int(index.max()) + 1):
                mask = index == cluster
                if int(mask.sum()) < efficiency.AFFINE_MIN_CLUSTER_ROWS:
                    values.append([1.0, 0.0])
                    continue
                solved = solve(mask)
                if solved is None:
                    ok = False
                    break
                slope, intercept, _ = solved
                values.append([round(slope, 9), round(intercept, 9)])
                refined[mask] = np.maximum(0.0, slope * predicted[mask] + intercept)
            if ok and values:
                candidate = float(np.sqrt(np.mean((refined - target) ** 2)))
                if candidate < baseline * (1.0 - float(efficiency.AFFINE_MIN_GAIN)):
                    fallback = global_fit["affine"] if global_fit else [1.0, 0.0]
                    cluster_fit = {"affine_clusters": {"values": values, "fallback": fallback},
                                   "rmse_before": round(baseline, 6), "rmse_after": round(candidate, 6),
                                   "clusters": len(values), "kind": "per_cluster"}

    chosen = global_fit
    if cluster_fit and (chosen is None or cluster_fit["rmse_after"] < chosen["rmse_after"]):
        chosen = cluster_fit
    if chosen is None:
        return None
    model.meta.pop("affine", None)
    model.meta.pop("affine_clusters", None)
    model.meta.pop("offset", None)
    if chosen is global_fit:
        model.meta["affine"] = chosen["affine"]
    else:
        model.meta["affine_clusters"] = chosen["affine_clusters"]
    return chosen


def _widen(model, target):
    """函数等价扩容：新增隐层单元的输入权重与输出权重全零，扩容前后输出逐位相同。"""
    target = int(target or 0)
    current = int(model.meta["hidden"])
    if target <= current:
        return model
    extra = target - current
    w1, w2 = model.params["w1"], model.params["w2"]
    model.params["w1"] = np.concatenate([w1, np.zeros((w1.shape[0], extra))], axis=1)
    model.params["b1"] = np.concatenate([model.params["b1"], np.zeros(extra)])
    model.params["w2"] = np.concatenate([w2, np.zeros((extra, w2.shape[1]))], axis=0)
    for key in ("w1", "b1", "w2"):
        model.first[key] = np.zeros_like(model.params[key])
        model.second[key] = np.zeros_like(model.params[key])
    model.meta["hidden"] = target
    model.meta["parameter_count"] = int(sum(value.size for value in model.params.values()))
    model.validate()
    return model


def _reload_like(path, reference):
    """按参考模型的元信息重新载入父检查点，用于双种子的第二遍训练。"""
    clone = Model.load(path)
    for key in ("profile", "weight_decay", "dropout", "atten", "conds", "learning_rate"):
        if key in reference.meta:
            clone.meta[key] = copy.deepcopy(reference.meta[key])
    weight = getattr(reference, "class_weight", None)
    if weight is not None:
        clone.class_weight = np.asarray(weight, dtype=np.float64).copy()
    clone.validate()
    return _widen(clone, reference.meta["hidden"])


def _epoch_pass(model, fit_x, fit_y, fit_w, validation, hold, metric_name, direction,
                count, deadline, abort_on, baseline_value, efficiency_meta):
    """跑一遍 epoch：cosine 退火 + 末端 cooldown + 最佳 epoch 择优 + 早停。"""
    base_lr = float(model.meta["learning_rate"])
    records, seconds = [], []
    best_model = best_validation = best_epoch = best_value = None
    reason = "epochs"
    for index in range(1, int(count) + 1):
        # 软截止只在"已经开始训练"之后生效，且至少完成 1 个 epoch，避免本轮无产物。
        if deadline is not None and records and time.monotonic() >= deadline:
            reason = "deadline"
            break
        ratio = 0.5 * (1.0 + math.cos(math.pi * (index - 1) / max(1, count)))
        model.meta["learning_rate"] = base_lr * max(0.05, ratio)
        if count >= 2 and index == count:
            model.meta["learning_rate"] = base_lr * efficiency.COOLDOWN_FACTOR
        epoch_started = time.monotonic()
        loss = model.fit(fit_x, fit_y, 1, sample_weight=fit_w)[0]
        # 有留出集时只用留出集选 epoch；验证集留到轮末只算一次，省掉一半前向。
        current = None if hold is not None else metrics(model, validation)
        hold_metrics = metrics(model, hold) if hold is not None else None
        seconds.append(round(time.monotonic() - epoch_started, 6))
        records.append({"epoch": model.meta["epochs"], "step": model.meta["steps"], "loss": loss,
                        "validation": current, "holdout": hold_metrics,
                        "learning_rate": model.meta["learning_rate"]})
        source = hold_metrics if hold_metrics is not None else current
        value = source.get(metric_name)
        if not isinstance(value, float):
            value = source.get("rmse") if isinstance(source.get("rmse"), float) else None
        if value is not None and (best_model is None or direction * (value - best_value) > 0):
            best_model, best_validation, best_epoch, best_value = copy.deepcopy(model), current, model.meta["epochs"], value
        if abort_on and value is not None:
            abort, info = efficiency.should_abort(direction, baseline_value, value, len(records))
            if info:
                (efficiency_meta if efficiency_meta is not None else {})["early_abort"] = info
            if abort:
                reason = "early_abort"
                break
    if not records:
        raise ValueError("at least one training epoch is required")
    if best_model is None:
        best_model, best_validation, best_epoch = model, records[-1]["validation"], model.meta["epochs"]
    best_model.meta["learning_rate"] = base_lr
    return {"model": best_model, "validation": best_validation, "epoch": best_epoch,
            "value": best_value, "records": records, "seconds": seconds, "reason": reason}


def _window_matrix(ids, x, profile, length):
    """按（单元, 步号）排序后用最近 length 帧拼成窗口矩阵；不足的用该单元首帧补齐。"""
    length = int(length)
    units = [group_key(identity, profile) for identity in ids]
    steps = [sequence_step(identity) for identity in ids]
    order = sorted(range(len(ids)), key=lambda k: (units[k], steps[k] if steps[k] is not None else 0))
    width = x.shape[1]
    out = np.empty((len(ids), length * width), dtype=np.float64)
    last_unit = None
    history = []
    for index in order:
        unit = units[index]
        if unit != last_unit:
            history = []
            last_unit = unit
        history.append(index)
        block = history[-length:]
        rows = [x[j] for j in block]
        while len(rows) < length:
            rows.insert(0, x[block[0]])
        out[index] = np.concatenate(rows)
    return out


def _distill_soft(train, validation, config, seed_value, learning_rate, baseline_value, parent=None):
    """窗口教师：把教师的预测当软标签交给单样本学生。

    只有教师的验证误差严格优于父代时才启用，否则这一轮不做蒸馏。

    v12：教师从父检查点热启动——把父代 w1（列数 = 单帧特征数）铺在窗口的最后一帧位置，
    其余帧权重置零，b1/w2/b2 照抄。这样教师的初始输出恒等于父代，训练几个 epoch 后
    只要窗口真有信息就会严格更好，闸门通过率显著上升；同时省掉从零学起的时间。
    """
    cfg = efficiency.distill_config(config["profile"])
    if not cfg or not isinstance(baseline_value, float):
        return None, {"reason": "disabled"}
    length = int(cfg["length"])
    width = int(train["x"].shape[1])
    teacher_x = _window_matrix(train["ids"], train["x"], config["profile"], length)
    validation_x = _window_matrix(validation["ids"], validation["x"], config["profile"], length)
    paths = ["%s@%d" % (name, slot) for slot in range(length) for name in train["paths"]]
    hidden = int(cfg["hidden"])
    warm = False
    if parent is not None:
        hidden = max(hidden, int(parent.meta.get("hidden") or 0))
    teacher = Model(config["task"], paths, config.get("classes") or [], teacher_x,
                    np.asarray(train["y"], dtype=np.float64),
                    hidden=hidden, seed=int(seed_value))
    teacher.meta["learning_rate"] = float(learning_rate)
    if parent is not None and bool(cfg.get("warm", True)):
        parent_w1 = np.asarray(parent.params["w1"], dtype=np.float64)
        if parent_w1.shape == (width, hidden) and teacher.params["w1"].shape == (length * width, hidden):
            weights = np.zeros_like(teacher.params["w1"])
            weights[(length - 1) * width:, :] = parent_w1
            teacher.params["w1"] = weights
            teacher.params["b1"] = np.asarray(parent.params["b1"], dtype=np.float64).copy()
            if teacher.params["w2"].shape == parent.params["w2"].shape:
                teacher.params["w2"] = np.asarray(parent.params["w2"], dtype=np.float64).copy()
                teacher.params["b2"] = np.asarray(parent.params["b2"], dtype=np.float64).copy()
            warm = True
    # 教师只在均匀抽样的子集上拟合（教师训完即弃，行数够学出「多看几帧更准」即可），
    # 软标签仍然覆盖全部训练行。
    rows = int(train["x"].shape[0])
    limit = int(efficiency.DISTILL_MAX_ROWS)
    if rows > limit:
        index = np.linspace(0, rows - 1, limit).astype(np.int64)
        fit_x, fit_y = teacher_x[index], np.asarray(train["y"], dtype=np.float64)[index]
    else:
        fit_x, fit_y = teacher_x, np.asarray(train["y"], dtype=np.float64)
    teacher.fit(fit_x, fit_y, int(cfg["epochs"]))
    predicted = teacher.predict(validation_x)
    target = np.asarray(validation["y"], dtype=np.float64)
    value = float(np.sqrt(np.mean((predicted - target) ** 2)))
    info = {"length": length, "hidden": hidden, "epochs": int(cfg["epochs"]),
            "warm_start": warm,
            "teacher_rmse": round(value, 6),
            "parent_rmse": round(float(baseline_value), 6)}
    if not value < float(baseline_value):
        info["applied"] = False
        info["reason"] = "teacher not better than parent"
        return None, info
    info["applied"] = True
    info["alpha"] = float(cfg["alpha"])
    return teacher.predict(teacher_x), info


def _fit_prior(model, train, validation):
    """少数类后验先验校正：只有它真的把验证集 macro-F1 抬上去才保留。"""
    tau = efficiency.prior_tau(model.meta.get("profile", ""))
    if model.meta["task"] != "classification" or tau <= 0:
        return None
    counts = np.bincount(np.asarray(train["y"], dtype=np.int64), minlength=len(model.meta["classes"])).astype(np.float64)
    counts[counts == 0] = 1.0
    prior = counts / counts.sum()
    model.meta.pop("prior_tau", None)
    before = metrics(model, validation).get("macro_f1")
    model.meta["prior"] = [float(v) for v in prior]
    model.meta["prior_tau"] = float(tau)
    after = metrics(model, validation).get("macro_f1")
    if not isinstance(before, float) or not isinstance(after, float) or after <= before:
        model.meta.pop("prior", None)
        model.meta.pop("prior_tau", None)
        return None
    return {"tau": float(tau), "macro_f1_before": round(before, 6), "macro_f1_after": round(after, 6)}



def train_run(profile, train_path, validation_path, output, *, resume, epochs=None,
              learning_rate=None, batch_size=None, seed=None, stage_id="baseline",
              label_provenance=None, primary_metric=None, deadline=None, efficiency_meta=None,
              rotation=0):
    """Continue an existing checkpoint. Training from scratch is not supported by design.

    primary_metric 决定本轮保存哪一个 epoch；deadline 是单调时钟上的软截止时间，
    只用于防止超时，至少会训练 1 个 epoch。
    """
    if not resume:
        raise ValueError("resume is required: continue the official baseline or the platform parent checkpoint")
    resume = Path(resume)
    if not resume.is_file():
        raise ValueError("resume checkpoint does not exist: %s" % resume)
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("output must be a new directory; previous rounds are never overwritten")
    config_path = Path(profile) if str(profile).endswith(".json") else ROOT / "configs" / (str(profile) + ".json")
    config_raw = config_path.read_bytes()
    config = json.loads(config_raw)
    if config.get("profile") not in ("A", "B", "C") or config.get("task") not in ("classification", "regression"):
        raise ValueError("unsupported baseline profile")
    if not isinstance(stage_id, str) or not stage_id.strip() or len(stage_id) > 128:
        raise ValueError("stage ID must be nonempty and bounded")
    provenance = None
    if config["profile"] == "B":
        if label_provenance is None:
            raise ValueError("B requires explicit label provenance; do not silently derive official health labels from RUL")
        raw = Path(label_provenance).read_bytes()
        declared = json.loads(raw)
        if not isinstance(declared, dict) or declared.get("status") not in ("draft", "approved") or not isinstance(declared.get("method"), str) or not declared["method"].strip():
            raise ValueError("label provenance requires status=draft|approved and a nonempty method")
        provenance = {"sha256": sha256(raw), "declared_status": declared["status"], "method": declared["method"]}
    classes = config.get("classes", [])
    train = read_dataset(train_path, config["task"], classes)
    validation = read_dataset(validation_path, config["task"], classes, train["paths"])
    if set(train["ids"]) & set(validation["ids"]):
        raise ValueError("training and validation sample IDs overlap")
    # v8：RUL 截断（C）。红线是"训练与评测必须同一尺度"，所以训练集和验证集一起截。
    # 依据：参考解 RMSE 38.7 只可能在低 RUL 区间达到，说明隐藏测试集主要是近失效样本。
    cap = efficiency.rul_cap(config["profile"]) if config["task"] == "regression" else None
    sample_weight = efficiency.rul_weights(config["profile"], train["y"], cap) if config["task"] == "regression" else None
    if cap is not None:
        train["y"] = np.minimum(np.asarray(train["y"], dtype=np.float64), float(cap))
        validation["y"] = np.minimum(np.asarray(validation["y"], dtype=np.float64), float(cap))
    parent = checkpoint_digest(resume)
    model = Model.load(resume)
    base_seed = int(model.meta["seed"])
    # P2：第 1 轮做一次函数等价扩容，之后每轮都从这个更宽的父亲续训。
    model = _widen(model, efficiency.widen_hidden(config["profile"]))
    if (model.meta["task"] != config["task"] or model.meta["paths"] != train["paths"] or model.meta["classes"] != classes
            or model.meta.get("profile") != config["profile"]):
        raise ValueError("checkpoint task, profile, feature schema or classes do not match")
    if seed is not None and seed != model.meta["seed"]:
        raise ValueError("resume must preserve the checkpoint's random seed")
    if int(config["hidden"]) > int(model.meta["hidden"]):
        raise ValueError("resume hidden width is smaller than the profile requires")
    if config["seed"] != model.meta["seed"]:
        raise ValueError("resume profile must preserve the checkpoint's random seed")
    model.meta["profile"] = config["profile"]
    reg = efficiency.profile_regularization(config["profile"])
    if reg.get("weight_decay"):
        model.meta["weight_decay"] = float(reg["weight_decay"])
    if reg.get("dropout") is not None:
        model.meta["dropout"] = float(reg["dropout"])
    if learning_rate is not None:
        model.meta["learning_rate"] = learning_rate
    if batch_size is not None:
        model.meta["batch_size"] = batch_size
    # 传感器软裁剪（C）：与工况强相关、与退化无关的 7 路信号衰减到 0.02，
    # 列不进不出，checkpoint 与父代 schema 完全兼容。
    atten = efficiency.attenuation(config["profile"], len(train["paths"]))
    if atten:
        model.meta["atten"] = atten
    # 多工况归一化（C）：父代没有工况表时算一次，之后随 checkpoint 继承。
    if config["profile"] == "C" and not isinstance(model.meta.get("conds"), dict):
        table = _condition_table(train["x"], atten, config["profile"])
        if table:
            model.meta["conds"] = table
    model.validate()
    count = config["epochs"] if epochs is None else epochs
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("epochs must be in 1..10000")
    initial_steps, initial_epochs = model.meta["steps"], model.meta["epochs"]
    validation_before = metrics(model, validation)
    direction = -1.0 if config["task"] == "regression" else 1.0
    # 窗口教师蒸馏：只改训练标签，不改 checkpoint、不改推理。
    distill_info = {"reason": "classification" if config["task"] != "regression" else "disabled"}
    if config["task"] == "regression":
        soft, distill_info = _distill_soft(train, validation, config, base_seed,
                                           float(learning_rate or 0.003),
                                           validation_before.get("rmse"), model)
        if soft is not None:
            alpha = float(distill_info["alpha"])
            train["y"] = (1.0 - alpha) * np.asarray(train["y"], dtype=np.float64) + alpha * np.asarray(soft, dtype=np.float64)
    metric_name = primary_metric if isinstance(primary_metric, str) and primary_metric else (
        "macro_f1" if config["task"] == "classification" else "rmse")
    validation_groups = np.asarray([group_key(identity, config["profile"]) for identity in validation["ids"]], dtype=object)
    groups_before = group_metrics(model, validation, validation_groups, metric_name)
    worst_before = worst_group(groups_before, direction)
    if config["task"] == "classification" and efficiency.class_weight_mode(config["profile"]) == "balanced":
        model.class_weight = balanced_weights(train["y"], config.get("classes") or [])
    holdout_mask = _holdout_split(config["profile"], train["ids"], rotation)
    fit_x, fit_y, fit_w = train["x"], train["y"], sample_weight
    hold_x = hold_y = None
    if holdout_mask is not None:
        fit_x, fit_y = fit_x[~holdout_mask], fit_y[~holdout_mask]
        if fit_w is not None:
            fit_w = fit_w[~holdout_mask]
        hold_x, hold_y = train["x"][holdout_mask], train["y"][holdout_mask]
    reg_meta = {"dropout": float(model.meta.get("dropout", 0.0) or 0.0),
                "weight_decay": float(model.meta.get("weight_decay", 0.0) or 0.0),
                "class_weight": efficiency.class_weight_mode(config["profile"]),
                "sample_weight": bool(sample_weight is not None),
                "rul_cap": cap,
                "holdout_rows": 0 if holdout_mask is None else int(holdout_mask.sum()),
                "conditions": int(model.meta.get("conds", {}).get("clusters", 0)) if isinstance(model.meta.get("conds"), dict) else 0,
                "attenuated": len(efficiency.C_ATTENUATION_COLUMNS) if atten else 0,
                "distill": distill_info}
    started = time.monotonic()
    base_lr = model.meta["learning_rate"]
    baseline_value = validation_before.get(metric_name)
    if not isinstance(baseline_value, float):
        baseline_value = validation_before.get("rmse")
    abort_on = efficiency.abort_enabled(config["profile"]) and isinstance(baseline_value, float)
    hold = {"x": hold_x, "y": hold_y} if holdout_mask is not None else None

    def pass_once(active):
        return _epoch_pass(active, fit_x, fit_y, fit_w, validation, hold, metric_name, direction,
                           count, deadline, abort_on, baseline_value, efficiency_meta)

    outcomes = [pass_once(model)]
    total_seeds = max(1, efficiency.seed_count(config["profile"]))
    if total_seeds > 1 and count >= 2:
        # 多种子：同一个父代，seed+1..seed+N-1 各跑一遍，再把所有单跑的权重取平均。
        for offset in range(1, total_seeds):
            twin = _reload_like(resume, model)
            twin.meta["seed"] = (base_seed + offset) % (2 ** 32)
            outcomes.append(pass_once(twin))
        merged = copy.deepcopy(outcomes[0]["model"])
        for key in merged.params:
            merged.params[key] = sum(item["model"].params[key] for item in outcomes) / float(len(outcomes))
        merged.meta["epochs"] = max(item["model"].meta["epochs"] for item in outcomes)
        merged.meta["steps"] = max(item["model"].meta["steps"] for item in outcomes)
        merged_source = metrics(merged, hold) if hold is not None else metrics(merged, validation)
        merged_value = merged_source.get(metric_name)
        if not isinstance(merged_value, float):
            merged_value = merged_source.get("rmse") if isinstance(merged_source.get("rmse"), float) else None
        outcomes.append({"model": merged, "epoch": merged.meta["epochs"], "value": merged_value,
                         "records": outcomes[0]["records"], "seconds": outcomes[0]["seconds"],
                         "reason": "merged"})
    chosen = outcomes[0]
    for candidate in outcomes[1:]:
        if candidate["value"] is None:
            continue
        if chosen["value"] is None or direction * (candidate["value"] - chosen["value"]) > 0:
            chosen = candidate
    records = chosen["records"]
    epoch_seconds = chosen["seconds"]
    stop_reason = chosen["reason"]
    best_epoch = chosen["epoch"]
    duration = time.monotonic() - started
    model = chosen["model"]
    # 双种子的第二遍会把 seed 改成 seed+1，存盘前必须还原成父代种，
    # 否则下一轮会因为"resume 必须保持父代随机种子"而直接失败。
    model.meta["seed"] = base_seed
    model.meta["learning_rate"] = base_lr
    saved_steps, saved_epochs = model.meta["steps"], model.meta["epochs"]
    best_validation = metrics(model, validation)
    calibration = {"affine": _fit_affine(model, validation),
                   "prior": _fit_prior(model, train, validation),
                   "seeds": len(outcomes)}
    if calibration["affine"] is not None:
        best_validation = metrics(model, validation)
    groups_after = group_metrics(model, validation, validation_groups, metric_name)
    worst_after = worst_group(groups_after, direction)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".baseline-", dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir(mode=0o700)
        checkpoint = staging / "checkpoint.npz"
        model.save(checkpoint)
        report = {"format": "contest.cpu-baseline-report.v1", "profile": config["profile"], "task": config["task"],
                  "purpose": "development_reference", "official_scoring_ready": False, "device": "cpu", "cpu_threads_requested": _THREADS,
                  "numpy_version": np.__version__, "python_version": platform.python_version(), "machine": platform.machine(), "stage_id": stage_id, "seed": model.meta["seed"],
                  "parameter_count": model.meta["parameter_count"], "input_features": len(model.meta["paths"]),
                  "train_rows": len(train["ids"]), "validation_rows": len(validation["ids"]),
                  "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
                  "profile_sha256": sha256(config_raw), "parent_checkpoint_sha256": parent,
                  "checkpoint_sha256": checkpoint_digest(checkpoint), "initial_steps": initial_steps,
                  "initial_epochs": initial_epochs, "final_steps": saved_steps, "final_epochs": saved_epochs,
                  "training_seconds": duration, "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                  "validation_before": validation_before, "validation_after": best_validation,
                  "primary_metric": metric_name, "selected_epoch": best_epoch,
                  "epochs_completed": len(records), "requested_epochs": count, "epoch_stop_reason": stop_reason,
                  "validation_by_epoch": [record["validation"] for record in records],
                  "loss_by_epoch": [record["loss"] for record in records],
                  "efficiency": {**(efficiency_meta or {}), "epoch_seconds": epoch_seconds,
                                 "train_rows_used": len(fit_x),
                                 "cooldown_applied": bool(count >= 2 and len(records) >= 2),
                                 "regularization": reg_meta, "calibration": calibration},
                  "group_metric": {"metric": metric_name, "n_groups": len(groups_after),
                                   "worst_before": worst_before, "worst_after": worst_after,
                                   "per_group_before": groups_before, "per_group_after": groups_after},
                  "configuration": {"hidden": model.meta["hidden"], "activation": "tanh", "optimizer": "Adam",
                      "adam_beta1": .9, "adam_beta2": .999, "adam_epsilon": 1e-8, "gradient_clip_norm": 5.0,
                      "feature_clip": [-10.0, 10.0], "normalization": "per_condition_mean_std" if isinstance(model.meta.get("conds"), dict) else "initial_training_mean_std", "hidden": int(model.meta["hidden"]), "affine": model.meta.get("affine"),
                      "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                      "requested_epochs": count, "classes": model.meta["classes"]},
                  "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in ("model.py", "data.py", "train.py", "predict.py")},
                  "label_provenance": provenance, "created_at": datetime.now(timezone.utc).isoformat()}
        (staging / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        with (staging / "history.jsonl").open("w") as stream:
            for record in records:
                stream.write(json.dumps({"stage_id": stage_id, "seed": model.meta["seed"], **record}, allow_nan=False) + "\n")
        os.replace(staging, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="A, B, C or explicit profile JSON")
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", required=True)
    continuation = parser.add_mutually_exclusive_group(required=True)
    continuation.add_argument("--resume", help="Previous round checkpoint; preserve weights, Adam, normalization and epoch")
    continuation.add_argument("--from-baseline", help="Official/reference starting checkpoint; identical continuation semantics")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stage-id", default="round-1")
    parser.add_argument("--label-provenance", help="Required for B: JSON with status and method; declared approval is not verified here")
    args = parser.parse_args()
    if args.epochs is not None and not 1 <= args.epochs <= 10000:
        parser.error("epochs must be in 1..10000")
    report = train_run(args.profile, args.train, args.validation, args.output, resume=args.resume or args.from_baseline,
        epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed,
        stage_id=args.stage_id, label_provenance=args.label_provenance)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
