"""Small query-state classifier. Scores are NOT certified recall probabilities.

Fit on training query trajectories, then select an early-stop threshold using
first-stop decisions on disjoint calibration queries. No ground truth is used
by inference. The caller must retrain when the data/workload changes.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


FEATURES = (
    "partition_fraction", "row_fraction", "log_matches_per_k", "local_selectivity",
    "last_partition_density", "density_std", "topk_retention",
    "log_current_centroid_distance", "log_next_centroid_distance",
    "relative_centroid_gap", "next_centroid_over_kth_distance",
)
GEOMETRY = (7, 8, 9, 10)


@dataclass
class RecallModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    intercept: float
    k: int = 100
    target: float = 0.9
    threshold: float = 1.1  # disabled until calibrated
    geometry: bool = True
    batch_size: int = 0  # 0 means unspecified (e.g. unit-test models)
    dimension: int = 0

    @classmethod
    def fit(cls, x, recall, *, k=100, target=0.9, geometry=True, iterations=600,
            batch_size=0, dimension=0):
        x = np.asarray(x, dtype=float)
        recall = np.asarray(recall, dtype=float)
        if (recall.ndim != 1 or not np.isfinite(recall).all()
                or np.any((recall < 0) | (recall > 1))):
            raise ValueError("recall labels must be finite values in [0, 1]")
        y = (recall >= target).astype(float)
        if (x.ndim != 2 or x.shape[1] != len(FEATURES) or len(x) == 0
                or len(y) != len(x) or not np.isfinite(x).all()):
            raise ValueError("expected finite, nonempty training states and labels")
        if k < 1 or not 0 < target <= 1 or iterations < 1 or batch_size < 0 or dimension < 0:
            raise ValueError("invalid model target, size, or training configuration")
        mean, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
        z = np.clip((x - mean) / scale, -12, 12)
        if not geometry:
            z[:, GEOMETRY] = 0
        w, b = np.zeros(x.shape[1]), 0.0
        # Deterministic full-batch logistic regression; modest L2 regularization.
        for _ in range(iterations):
            p = 1 / (1 + np.exp(-np.clip(z @ w + b, -35, 35)))
            error = p - y
            w -= 0.1 * (z.T @ error / len(y) + 0.01 * w)
            b -= 0.1 * error.mean()
        return cls(mean, scale, w, float(b), k=k, target=target, geometry=geometry,
                   batch_size=batch_size, dimension=dimension)

    def score(self, features):
        x = np.asarray(features, dtype=float)
        if x.shape[-1:] != (len(FEATURES),) or not np.isfinite(x).all():
            raise ValueError("invalid recall features")
        z = np.clip((x - self.mean) / self.scale, -12, 12)
        if not self.geometry:
            z[..., GEOMETRY] = 0
        return 1 / (1 + np.exp(-np.clip(z @ self.weights + self.intercept, -35, 35)))

    def save(self, path):
        data = dict(version=1, features=list(FEATURES), mean=self.mean.tolist(),
                    scale=self.scale.tolist(), weights=self.weights.tolist(),
                    intercept=self.intercept, k=self.k, target=self.target,
                    threshold=self.threshold, geometry=self.geometry,
                    batch_size=self.batch_size, dimension=self.dimension)
        Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.pop("version") != 1 or data.pop("features") != list(FEATURES):
            raise ValueError("incompatible recall model schema")
        for key in ("mean", "scale", "weights"):
            data[key] = np.asarray(data[key], dtype=float)
            if data[key].shape != (len(FEATURES),) or not np.isfinite(data[key]).all():
                raise ValueError("invalid recall model coefficients")
        if (np.any(data["scale"] <= 0) or data["k"] < 1
                or not 0 < data["target"] <= 1
                or not np.isfinite([data["threshold"], data["intercept"]]).all()
                or not 0 <= data["threshold"] <= 1.1):
            raise ValueError("invalid recall model settings")
        if data.get("batch_size", 0) < 0 or data.get("dimension", 0) < 0:
            raise ValueError("invalid recall model context")
        return cls(**data)


def replay(model, trajectory, threshold):
    """First reachable stopping state, or exact completion/fallback (recall=1)."""
    for state in trajectory:
        if state["blocked"]:
            return 1.0, False
        if state["complete"]:
            return 1.0, False
        if state["eligible"] and float(model.score(state["features"])) >= threshold:
            return state["recall"], True
    return 1.0, False


def calibrate_threshold(model, cases, max_miss_rate=0.05, min_queries=30):
    """Select from a fixed grid on disjoint calibration queries only.

    A query counts as a failure if ANY of its filters stops below target.
    Require enough distinct queries with early stops; otherwise disable them.
    This is empirical threshold selection, not a statistical recall guarantee.
    """
    if not 0 <= max_miss_rate < 1 or min_queries < 1 or not cases:
        raise ValueError("invalid calibration budget or empty cases")
    trials = []
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99):
        stopped, failed = set(), set()
        for case in cases:
            recall, early = replay(model, case["states"], threshold)
            if early:
                stopped.add(case["query_id"])
                if recall < model.target:
                    failed.add(case["query_id"])
        rate = len(failed) / max(1, len(stopped))
        trials.append(dict(threshold=threshold, stopped_queries=len(stopped),
                           failed_queries=len(failed), empirical_miss_rate=rate))
    valid = [t for t in trials if t["stopped_queries"] >= min_queries
             and t["empirical_miss_rate"] <= max_miss_rate]
    model.threshold = valid[0]["threshold"] if valid else 1.1
    return dict(threshold=model.threshold, trials=trials,
                min_queries=min_queries, max_miss_rate=max_miss_rate,
                warning="Empirical calibration only; evaluate untouched test queries.")
