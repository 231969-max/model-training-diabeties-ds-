"""Missingness-conditional conformal triage: numpy-only inference core.

Used by the research experiments. The deployed service, backend/src/TriageEngine.php, is a
port of this module and is tested against its output. No PyTorch is needed at serving time: the robust
TabTransformer (A4) has a single categorical token, so its Transformer encoder
is a function of one 3-valued input and can be tabulated without approximation.
"""
import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

LABS = ["hba1c", "glucose_fasting", "glucose_postprandial"]


class NumpyTriageNet:
    """Exact numpy evaluation of the trained A4 network in eval mode."""

    def __init__(self, cat_table: np.ndarray, weights: Sequence[Tuple[np.ndarray, np.ndarray]]):
        self.cat_table = np.asarray(cat_table, dtype=np.float64)
        self.weights = [(np.asarray(w, dtype=np.float64), np.asarray(b, dtype=np.float64)) for w, b in weights]

    def logits(self, x_num: np.ndarray, x_cat: np.ndarray, m_num: np.ndarray) -> np.ndarray:
        h = np.concatenate([self.cat_table[np.asarray(x_cat).reshape(-1)], x_num, m_num], axis=1)
        for i, (w, b) in enumerate(self.weights):
            h = h @ w.T + b
            if i < len(self.weights) - 1:
                h = np.maximum(h, 0.0)
        return h[:, 0]


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected (1 - alpha) quantile; +inf if n is too small."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(np.partition(scores, k - 1)[k - 1])


def class_thresholds(logits: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[float, float]:
    """Label-conditional thresholds in logit space.

    Label 1 is kept iff logit >= t1; label 0 is kept iff logit <= t0. Because the
    score 1 - p(y) is monotone in the logit, this equals the usual score-based
    rule and does not depend on temperature scaling.
    """
    t1 = -conformal_quantile(-logits[y == 1], alpha)
    t0 = conformal_quantile(logits[y == 0], alpha)
    return t0, t1


def prediction_sets(logits: np.ndarray, t0, t1) -> np.ndarray:
    """Boolean [N, 2]: whether labels 0 and 1 are in each conformal set."""
    return np.stack([logits <= t0, logits >= t1], axis=1)


def mask_key(missing: Sequence[int]) -> str:
    return "".join("1" if int(m) else "0" for m in missing)


# Grid resolution used when scanning a missing lab for decision intervals (lab units).
LAB_STEP = {"hba1c": 0.05, "glucose_fasting": 1.0, "glucose_postprandial": 1.0}
ADA_CUTOFF = {"hba1c": 6.5, "glucose_fasting": 126.0, "glucose_postprandial": 200.0}


def decisions_from_sets(sets: np.ndarray) -> np.ndarray:
    """'low_risk' / 'high_risk' / 'defer' per row of a boolean [N, 2] set array."""
    out = np.full(len(sets), "defer", dtype=object)
    out[sets[:, 0] & ~sets[:, 1]] = "low_risk"
    out[sets[:, 1] & ~sets[:, 0]] = "high_risk"
    return out


def decision_runs(grid: np.ndarray, decisions: Sequence[str]) -> List[Dict]:
    """Compresses a decision per grid value into contiguous [from, to] intervals."""
    runs: List[Dict] = []
    for v, d in zip(grid, decisions):
        if runs and runs[-1]["decision"] == d:
            runs[-1]["to"] = float(v)
        else:
            runs.append({"decision": str(d), "from": float(v), "to": float(v)})
    return runs


class TriageEngine:
    """Loads the exported artifact and triages one (possibly incomplete) record."""

    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            a = json.load(f)
        self.meta = a["meta"]
        self.num_cols: List[str] = a["num_cols"]
        self.cat_col: str = a["cat_col"]
        self.mean = np.array(a["scaler_mean"])
        self.scale = np.array(a["scaler_scale"])
        self.median = np.array(a["num_medians"])
        self.temperature = float(a["temperature"])
        self.ranges: Dict[str, List[float]] = a["valid_ranges"]
        self.thresholds: Dict[str, Dict[str, List[float]]] = a["thresholds"]
        self.resolution: Dict[str, Dict[str, Dict[str, float]]] = a["resolution"]
        self.net = NumpyTriageNet(np.array(a["cat_table"]), [(np.array(w), np.array(b)) for w, b in a["mlp"]])

    def decision_intervals(self, x_num, x_cat, m_num, missing, lab: str, key_a: str) -> List[Dict]:
        """Which result of the missing `lab` would give which decision, other inputs as entered.

        Exact for the model and the conformal thresholds of the pattern the record
        will have once `lab` is measured, up to the grid step LAB_STEP[lab].
        """
        j = self.num_cols.index(lab)
        lo, hi = self.ranges[lab]
        step = LAB_STEP[lab]
        grid = np.round(np.arange(np.ceil(lo / step) * step, hi + step / 2, step), 4)
        xn = np.repeat(x_num, len(grid), axis=0)
        mn = np.repeat(m_num, len(grid), axis=0)
        xn[:, j] = (grid - self.mean[j]) / self.scale[j]
        mn[:, j] = 0.0
        z = self.net.logits(xn, np.repeat(x_cat, len(grid)), mn)
        after = list(missing)
        after[1 + j] = False
        t0, t1 = self.thresholds[key_a][mask_key(after)]
        return decision_runs(grid, decisions_from_sets(prediction_sets(z, t0, t1)))

    @property
    def feature_order(self) -> List[str]:
        return [self.cat_col] + self.num_cols

    def _parse(self, record: Dict) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {}
        for col in self.feature_order:
            raw = record.get(col)
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                out[col] = None
                continue
            if isinstance(raw, bool):
                raw = int(raw)
            try:
                val = float(raw)
            except (TypeError, ValueError):
                raise ValueError(f"{col} must be a number or left blank")
            lo, hi = (0, 1) if col == self.cat_col else self.ranges[col]
            if not np.isfinite(val) or not lo <= val <= hi or (col == self.cat_col and val not in (0.0, 1.0)):
                raise ValueError(f"{col} must be between {lo} and {hi}, or left blank")
            out[col] = val
        return out

    def triage(self, record: Dict, alpha: float = 0.10) -> Dict:
        key_a = f"{float(alpha):.2f}"
        if key_a not in self.thresholds:
            raise ValueError(f"alpha must be one of {sorted(self.thresholds)}")
        vals = self._parse(record)
        missing = [vals[c] is None for c in self.feature_order]
        if all(missing):
            raise ValueError("At least one measurement is required")

        x_cat = np.array([2 if missing[0] else int(vals[self.cat_col])])
        raw = np.array([self.median[j] if vals[c] is None else vals[c] for j, c in enumerate(self.num_cols)])
        x_num = ((raw - self.mean) / self.scale)[None, :]
        m_num = np.array(missing[1:], dtype=float)[None, :]
        logit = float(self.net.logits(x_num, x_cat, m_num)[0])

        key = mask_key(missing)
        t0, t1 = self.thresholds[key_a][key]
        keep0, keep1 = bool(logit <= t0), bool(logit >= t1)
        labels = [lab for lab, k in (("non_diabetic", keep0), ("diabetic", keep1)) if k]
        decision = {(True, False): "low_risk", (False, True): "high_risk"}.get((keep0, keep1), "defer")

        next_test = None
        if decision == "defer":
            options = self.resolution[key_a].get(key, {})
            if options:
                best = max(options, key=options.get)
                next_test = {
                    "test": best,
                    "expected_resolution_rate": options[best],
                    "alternatives": options,
                    "decision_intervals": self.decision_intervals(x_num, x_cat, m_num, missing, best, key_a),
                }
        return {
            "probability_diabetic": float(1.0 / (1.0 + np.exp(-logit / self.temperature))),
            "prediction_set": labels,
            "decision": decision,
            "alpha": float(alpha),
            "target_coverage": round(1.0 - float(alpha), 4),
            "missing_features": [c for c, m in zip(self.feature_order, missing) if m],
            "next_best_test": next_test,
        }
