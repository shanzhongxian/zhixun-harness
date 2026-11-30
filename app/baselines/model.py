"""Small NumPy MLP + Adam. Checkpoints preserve every state needed to resume."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import zipfile

_THREADS = int(os.environ.get("BASELINE_CPU_THREADS", "1"))
if not 1 <= _THREADS <= 8:
    raise ValueError("BASELINE_CPU_THREADS must be between 1 and 8")
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = str(_THREADS)
import numpy as np

PARAMETERS = ("w1", "b1", "w2", "b2")
FORMAT = "contest.cpu-mlp.v1"
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024


class Model:
    def __init__(self, task, paths, classes, x, y, *, hidden=32, seed=42, learning_rate=.003, batch_size=128, weight_decay=0.0):
        if task not in ("classification", "regression") or not 1 <= hidden <= 128:
            raise ValueError("invalid model configuration")
        if x.ndim != 2 or x.shape[1] != len(paths):
            raise ValueError("feature schema mismatch")
        output = len(classes) if task == "classification" else 1
        if task == "classification" and (len(classes) < 2 or len(set(classes)) != len(classes)):
            raise ValueError("classification needs distinct classes")
        count = x.shape[1] * hidden + hidden + hidden * output + output
        if count >= 100000:
            raise ValueError("reference baseline must have fewer than 100,000 parameters")
        rng = np.random.default_rng(seed)
        self.params = {"w1": rng.normal(0, math.sqrt(1 / x.shape[1]), (x.shape[1], hidden)),
                       "b1": np.zeros(hidden), "w2": rng.normal(0, math.sqrt(1 / hidden), (hidden, output)),
                       "b2": np.zeros(output)}
        self.first = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.second = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-12] = 1
        self.meta = {"format": FORMAT, "device": "cpu", "task": task, "paths": paths,
                     "classes": list(classes), "hidden": hidden, "seed": seed, "epochs": 0, "steps": 0,
                     "learning_rate": learning_rate, "batch_size": batch_size, "weight_decay": float(weight_decay), "parameter_count": count,
                     "target_mean": float(y.mean()) if task == "regression" else 0.0,
                     "target_scale": max(float(y.std()), 1.0) if task == "regression" else 1.0}
        self.validate()

    def validate(self):
        m = self.meta
        if m.get("format") != FORMAT or m.get("device") != "cpu" or m.get("task") not in ("classification", "regression"):
            raise ValueError("unsupported checkpoint")
        for name in ("seed", "epochs", "steps", "hidden", "batch_size", "parameter_count"):
            if type(m.get(name)) is not int or m[name] < 0:
                raise ValueError("invalid checkpoint integer")
        if not 1 <= m["hidden"] <= 128 or not 1 <= m["batch_size"] <= 65536 or not 0 < m["parameter_count"] < 100000:
            raise ValueError("invalid checkpoint architecture")
        if not 0 <= m["seed"] < 2**32:
            raise ValueError("seed must fit an unsigned 32-bit integer")
        if not isinstance(m.get("paths"), list) or not 1 <= len(m["paths"]) <= 4096 or any(not isinstance(p, str) for p in m["paths"]) or len(set(m["paths"])) != len(m["paths"]):
            raise ValueError("invalid checkpoint feature schema")
        classes = m.get("classes")
        if not isinstance(classes, list) or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes):
            raise ValueError("invalid checkpoint classes")
        if (m["task"] == "classification" and len(classes) < 2) or (m["task"] == "regression" and classes):
            raise ValueError("invalid checkpoint classes")
        for name in ("learning_rate", "target_mean", "target_scale"):
            if isinstance(m.get(name), bool) or not isinstance(m.get(name), (float, int)) or not math.isfinite(m[name]):
                raise ValueError("invalid checkpoint numeric state")
        if not 0 < m["learning_rate"] <= 1 or m["target_scale"] <= 0:
            raise ValueError("invalid optimizer/scaler state")
        weight_decay = m.get("weight_decay", 0.0)
        if isinstance(weight_decay, bool) or not isinstance(weight_decay, (float, int)) or not math.isfinite(weight_decay) or not 0 <= weight_decay <= 1:
            raise ValueError("invalid weight decay")
        input_size, hidden = len(m["paths"]), m["hidden"]
        output = len(classes) if m["task"] == "classification" else 1
        shapes = {"w1": (input_size, hidden), "b1": (hidden,), "w2": (hidden, output), "b2": (output,)}
        for group in (self.params, self.first, self.second):
            if set(group) != set(PARAMETERS):
                raise ValueError("checkpoint tensors missing")
            for name, shape in shapes.items():
                if group[name].shape != shape or group[name].dtype != np.dtype("float64") or not np.all(np.isfinite(group[name])):
                    raise ValueError("checkpoint tensor shape or values invalid")
        if sum(value.size for value in self.params.values()) != m["parameter_count"]:
            raise ValueError("checkpoint parameter count mismatch")
        if self.mean.dtype != np.dtype("float64") or self.scale.dtype != np.dtype("float64") or self.mean.shape != (input_size,) or self.scale.shape != (input_size,) or not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0):
            raise ValueError("checkpoint normalization invalid")
        if any(np.any(value < 0) for value in self.second.values()):
            raise ValueError("invalid Adam second moment")

    def condition_of(self, x):
        """按工况设定量就近归簇；没有工况表时返回 None。

        v12：表里带 source 字段。source="settings" 表示设定量在末尾 3 列（实测列序），
        缺省按"前 3 列"读，兼容 v11 及以前写下的 checkpoint。
        """
        conds = self.meta.get("conds")
        if not isinstance(conds, dict):
            return None
        centers = np.asarray(conds.get("centers") or [], dtype=np.float64)
        if centers.ndim != 2 or centers.shape[0] < 1 or x.shape[1] < centers.shape[1]:
            return None
        width = centers.shape[1]
        if conds.get("source") == "settings":
            settings = x[:, x.shape[1] - width:]
        else:
            settings = x[:, :width]
        distance = ((settings[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        return distance.argmin(axis=1)

    def normalized(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.meta["paths"]) or not np.all(np.isfinite(x)):
            raise ValueError("invalid feature matrix")
        atten = self.meta.get("atten")
        if isinstance(atten, list) and len(atten) == x.shape[1]:
            x = x * np.asarray(atten, dtype=np.float64)
        index = self.condition_of(x)
        if index is None:
            return np.clip((x - self.mean) / self.scale, -10, 10)
        # 多工况：每个簇各用自己的一组均值/方差，避免 6 种工况被同一套统计量拉平。
        conds = self.meta["conds"]
        mean = np.asarray(conds["mean"], dtype=np.float64)[index]
        scale = np.asarray(conds["scale"], dtype=np.float64)[index]
        scale[scale < 1e-12] = 1.0
        return np.clip((x - mean) / scale, -10, 10)

    def forward(self, x):
        hidden = np.tanh(x @ self.params["w1"] + self.params["b1"])
        return hidden, hidden @ self.params["w2"] + self.params["b2"]

    def fit(self, x, y, epochs, sample_weight=None):
        if type(epochs) is not int or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be between 1 and 10000")
        x = self.normalized(x)
        weight = None
        if sample_weight is not None:
            weight = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            if weight.shape != (len(x),) or not np.all(np.isfinite(weight)) or np.any(weight < 0):
                raise ValueError("sample weight must be finite and nonnegative")
            if not float(weight.sum()) > 0:
                raise ValueError("sample weight sums to zero")
            weight = weight * (len(weight) / float(weight.sum()))
        if y.shape != (len(x),) or not len(x):
            raise ValueError("target shape mismatch")
        if self.meta["task"] == "regression":
            target = (y - self.meta["target_mean"]) / self.meta["target_scale"]
        else:
            if np.any(y < 0) or np.any(y >= len(self.meta["classes"])):
                raise ValueError("unknown class")
            target = y
        epoch_losses = []
        dropout = float(self.meta.get("dropout", 0.0) or 0.0)
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        weights = getattr(self, "class_weight", None)
        for _ in range(epochs):
            # Epoch-indexed shuffling makes split/resumed execution reproduce a continuous run.
            rng = np.random.default_rng(np.random.SeedSequence([self.meta["seed"], self.meta["epochs"]]))
            order = rng.permutation(len(x))
            loss_sum = 0.0
            for start in range(0, len(order), self.meta["batch_size"]):
                indices = order[start:start + self.meta["batch_size"]]
                batch, expected = x[indices], target[indices]
                # 训练态前向：dropout 只乘在隐藏层输出上，反向传播用未丢弃的 z 求导。
                z = np.tanh(batch @ self.params["w1"] + self.params["b1"])
                if dropout > 0.0:
                    keep = 1.0 - dropout
                    mask = (rng.random(z.shape) < keep) / keep
                    hidden = z * mask
                else:
                    mask, hidden = None, z
                logits = hidden @ self.params["w2"] + self.params["b2"]
                if self.meta["task"] == "classification":
                    logits -= logits.max(axis=1, keepdims=True)
                    probabilities = np.exp(logits)
                    probabilities /= probabilities.sum(axis=1, keepdims=True)
                    picked = probabilities[np.arange(len(indices)), expected]
                    if weights is not None:
                        sample = weights[expected]
                        loss_sum -= float((np.log(np.maximum(picked, 1e-300)) * sample).sum())
                    else:
                        loss_sum -= float(np.log(np.maximum(picked, 1e-300)).sum())
                    delta = probabilities
                    delta[np.arange(len(indices)), expected] -= 1
                    if weights is not None:
                        delta *= weights[expected][:, None]
                    delta /= len(indices)
                else:
                    error = logits[:, 0] - expected
                    if weight is not None:
                        batch_weight = weight[indices]
                        loss_sum += float(np.sum(error ** 2 * batch_weight))
                        delta = (2 * error * batch_weight / len(indices))[:, None]
                    else:
                        loss_sum += float(np.sum(error ** 2))
                        delta = (2 * error / len(indices))[:, None]
                if weight is not None and self.meta["task"] == "classification":
                    delta *= weight[indices][:, None]
                gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
                hidden_delta = (delta @ self.params["w2"].T) * (1 - z ** 2)
                if mask is not None:
                    hidden_delta *= mask
                gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
                norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
                if not math.isfinite(norm):
                    raise ValueError("nonfinite gradient")
                self.meta["steps"] += 1
                for name, gradient in gradients.items():
                    gradient *= min(1.0, 5.0 / max(norm, 1e-12))
                    self.first[name] = .9 * self.first[name] + .1 * gradient
                    self.second[name] = .999 * self.second[name] + .001 * gradient ** 2
                    first = self.first[name] / (1 - .9 ** self.meta["steps"])
                    second = self.second[name] / (1 - .999 ** self.meta["steps"])
                    self.params[name] -= self.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
                    if name in ("w1", "w2") and self.meta.get("weight_decay", 0.0) > 0:
                        self.params[name] -= self.meta["learning_rate"] * self.meta["weight_decay"] * self.params[name]
                if not all(np.all(np.isfinite(p)) for p in self.params.values()):
                    raise ValueError("nonfinite model state")
            self.meta["epochs"] += 1
            epoch_losses.append(loss_sum / len(x))
        self.validate()
        return epoch_losses

    def predict(self, x):
        _, logits = self.forward(self.normalized(x))
        if self.meta["task"] == "classification":
            logits -= logits.max(axis=1, keepdims=True)
            result = np.exp(logits)
            result /= result.sum(axis=1, keepdims=True)
            prior = self.meta.get("prior")
            tau = float(self.meta.get("prior_tau", 0.0) or 0.0)
            if isinstance(prior, list) and tau > 0 and len(prior) == result.shape[1]:
                # 后验先验校正：少数类被系统性压低时，按先验的负幂次把它抬回来。
                weights = np.asarray(prior, dtype=np.float64) ** (-tau)
                result = result * weights[None, :]
                result /= result.sum(axis=1, keepdims=True)
            return result
        raw = logits[:, 0] * self.meta["target_scale"] + self.meta["target_mean"]
        table = self.meta.get("affine_clusters")
        if isinstance(table, dict):
            params = np.asarray(table["values"], dtype=np.float64)
            fallback = np.asarray(table.get("fallback") or [1.0, 0.0], dtype=np.float64)
            index = self.condition_of(x)
            if index is None or len(params) == 0:
                raw = fallback[0] * raw + fallback[1]
            else:
                picked = params[np.clip(index, 0, len(params) - 1)]
                raw = picked[:, 0] * raw + picked[:, 1]
            return np.maximum(0, raw)
        affine = self.meta.get("affine")
        if isinstance(affine, list) and len(affine) == 2:
            raw = float(affine[0]) * raw + float(affine[1])
        else:
            raw = raw - float(self.meta.get("offset", 0.0) or 0.0)
        return np.maximum(0, raw)

    def predict_tta(self, x, repeats=4, noise=0.01):
        """推理期 TTA：对输入加小噪声多次前向取平均，只用于提交时的逐样本预测。"""
        base = self.predict(x)
        count = int(repeats)
        if count <= 1:
            return base
        rng = np.random.default_rng(20261130)
        spread = np.abs(self.scale) * float(noise)
        total = base
        for _ in range(count - 1):
            total = total + self.predict(x + rng.normal(0.0, 1.0, x.shape) * spread)
        return total / float(count)

    def save(self, path):
        self.validate()
        arrays = {**self.params, **{"adam_first_" + k: v for k, v in self.first.items()},
                  **{"adam_second_" + k: v for k, v in self.second.items()}, "mean": self.mean, "scale": self.scale,
                  "metadata": np.array(json.dumps(self.meta, sort_keys=True, separators=(",", ":"), allow_nan=False))}
        # Fixed ZIP metadata avoids changing the identity solely because of wall-clock time.
        with Path(path).open("xb") as stream, zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            for name in sorted(arrays):
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, arrays[name], allow_pickle=False)
                info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o600 << 16
                archive.writestr(info, buffer.getvalue())

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint must be a regular file no larger than 16 MiB")
        expected = {*PARAMETERS, *("adam_first_" + k for k in PARAMETERS), *("adam_second_" + k for k in PARAMETERS), "mean", "scale", "metadata"}
        with zipfile.ZipFile(path) as archive:
            names = [entry.filename for entry in archive.infolist()]
            if len(names) != len(expected) or set(names) != {name + ".npy" for name in expected} or sum(e.file_size for e in archive.infolist()) > MAX_CHECKPOINT_BYTES:
                raise ValueError("invalid checkpoint archive")
        with np.load(path, allow_pickle=False) as arrays:
            model = cls.__new__(cls)
            metadata = arrays["metadata"]
            if metadata.ndim != 0 or metadata.dtype.kind != "U":
                raise ValueError("invalid checkpoint metadata")
            model.meta = json.loads(str(metadata))
            model.params = {k: arrays[k].copy() for k in PARAMETERS}
            model.first = {k: arrays["adam_first_" + k].copy() for k in PARAMETERS}
            model.second = {k: arrays["adam_second_" + k].copy() for k in PARAMETERS}
            model.mean, model.scale = arrays["mean"].copy(), arrays["scale"].copy()
        model.validate()
        return model


def checkpoint_digest(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()
