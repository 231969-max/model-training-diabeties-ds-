"""Exports the trained scikit-learn pipelines to files the PHP backend can evaluate natively.

Run from the repository root after retraining:
    pip install -r backend/tools/requirements.txt
    python backend/tools/export_models.py

Writes backend/models/classifiers.json (preprocessing + logistic regression),
backend/models/random_forest.bin (all trees) and backend/tests/fixtures/parity.json
(reference outputs of the original Python models, which the PHP tests must match).

random_forest.bin, little-endian: "RF01", uint32 n_trees, n_trees x uint32 root index, then
14-byte nodes (uint16 feature, uint32 right child, float64 value). The left child is always
the next node. Leaves have feature 0xFFFF and store P(diabetic) as value.
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "backend")
sys.path.insert(0, ROOT)
from triage_core import TriageEngine  # noqa: E402

NODE = np.dtype([("feature", "<u2"), ("right", "<u4"), ("value", "<f8")])


def preprocessing(pipe):
    num, cat = pipe.named_steps["preprocessor"].transformers_[:2]
    return {
        "numerical": [{"name": n, "mean": float(m), "scale": float(s)}
                      for n, m, s in zip(num[2], num[1].mean_, num[1].scale_)],
        "categorical": [{"name": n, "values": [str(v) for v in vals]} for n, vals in zip(cat[2], cat[1].categories_)],
    }


def export_forest(clf, path):
    roots, parts, offset = [], [], 0
    for est in clf.estimators_:
        t = est.tree_
        leaf = t.children_left == -1
        assert (t.children_left[~leaf] == np.flatnonzero(~leaf) + 1).all()
        counts = t.value[:, 0, :]
        n = np.empty(t.node_count, dtype=NODE)
        n["feature"] = np.where(leaf, 0xFFFF, t.feature)
        n["right"] = np.where(leaf, 0, t.children_right + offset)
        n["value"] = np.where(leaf, counts[:, 1] / counts.sum(axis=1), t.threshold)
        roots.append(offset)
        parts.append(n)
        offset += t.node_count
    with open(path, "wb") as f:
        f.write(b"RF01" + np.uint32(len(roots)).tobytes() + np.array(roots, "<u4").tobytes())
        f.write(np.concatenate(parts).tobytes())


def predict_cases(rf, lr, rng):
    df = pd.read_csv(os.path.join(ROOT, "diabetes_processed.csv"))
    rows = df.iloc[rng.choice(len(df), 150, replace=False)][list(rf.feature_names_in_)]
    p_rf, p_lr = rf.predict_proba(rows)[:, 1], lr.predict_proba(rows)[:, 1]
    c_rf, c_lr = rf.predict(rows), lr.predict(rows)
    return [{"input": rec, "random_forest": float(a), "logistic_regression": float(b),
             "class_rf": int(c), "class_lr": int(d)}
            for rec, a, b, c, d in zip(json.loads(rows.to_json(orient="records")), p_rf, p_lr, c_rf, c_lr)]


def triage_cases(rng):
    engine = TriageEngine(os.path.join(OUT, "models", "triage_artifact.json"))
    cases = []
    while len(cases) < 200:
        rec = {engine.cat_col: int(rng.integers(0, 2))}
        rec.update({c: round(float(rng.uniform(*engine.ranges[c])), 1) for c in engine.num_cols})
        rec = {k: v for k, v in rec.items() if rng.random() > 0.35}
        if rec:
            alpha = float(rng.choice([0.10, 0.05]))
            cases.append({"input": rec, "alpha": alpha, "expected": engine.triage(rec, alpha)})
    return cases


def main():
    rf = joblib.load(os.path.join(ROOT, "random_forest_diabetes_model.pkl"))
    lr = joblib.load(os.path.join(ROOT, "logistic_regression_diabetes_model.pkl"))
    clf = lr.named_steps["classifier"]
    with open(os.path.join(OUT, "models", "classifiers.json"), "w", encoding="utf-8") as f:
        json.dump({"random_forest": preprocessing(rf),
                   "logistic_regression": {**preprocessing(lr), "coef": clf.coef_[0].tolist(),
                                           "intercept": float(clf.intercept_[0])}}, f, indent=1)
    export_forest(rf.named_steps["classifier"], os.path.join(OUT, "models", "random_forest.bin"))
    rng = np.random.default_rng(7)
    os.makedirs(os.path.join(OUT, "tests", "fixtures"), exist_ok=True)
    with open(os.path.join(OUT, "tests", "fixtures", "parity.json"), "w", encoding="utf-8") as f:
        json.dump({"predict": predict_cases(rf, lr, rng), "triage": triage_cases(rng)}, f)


if __name__ == "__main__":
    main()
