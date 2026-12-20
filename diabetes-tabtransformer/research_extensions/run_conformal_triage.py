"""Stage 9: missingness-conditional conformal triage with next-best-test ordering.

Part 1  coverage per missing-lab pattern: clean-calibrated vs pattern-calibrated.
Part 2  coverage under random (MCAR) missingness, per-patient pattern.
Part 3  sequential test ordering: how many labs are needed to reach a decision.
Part 4  export of the seed-42 artifact served by the PHP API.

Split use: thresholds come from Validation, the ordering policy from Train, and
Test is used only for the reported numbers.
"""
import itertools
import json
import os

import numpy as np
import pandas as pd

from triage_common import (  # noqa: E402
    DATA_PATH, DEVICE, EXT_METRICS_DIR, REPO_ROOT, SEEDS, TARGET_BINARY,
    export_numpy_net, load_raw_dataset, load_seed, transform_features,
)
from sklearn.ensemble import HistGradientBoostingClassifier

from research_extensions.corruptions import build_corrupted_inputs, inject_targeted_missingness
from research_extensions.metrics_calibration import PostHocCalibrator
from run_multiseed_validation import infer_base_logits
from triage_core import LABS, class_thresholds, mask_key, prediction_sets

ALPHAS = [0.05, 0.10]
LAB_SUBSETS = [tuple(c) for r in range(4) for c in itertools.combinations(LABS, r)]
MAX_STAGES = len(LABS) + 1  # a patient can be assessed at most 4 times while labs are added one by one
MIN_LAB_STARTS = {"no_labs": (), "fasting_glucose_only": ("glucose_fasting",)}


def set_stats(sets, y):
    single = sets.sum(1) == 1
    pred = sets[:, 1].astype(int)
    covered = sets[np.arange(len(y)), y]
    return {
        "coverage": covered.mean(), "coverage_0": covered[y == 0].mean(), "coverage_1": covered[y == 1].mean(),
        "decided_rate": single.mean(), "both_rate": (sets.sum(1) == 2).mean(), "empty_rate": (sets.sum(1) == 0).mean(),
        "decided_error": (pred[single] != y[single]).mean() if single.any() else np.nan,
        # Class-conditional coverage is not a predictive value, so report those separately.
        "ppv": y[single & (pred == 1)].mean() if (single & (pred == 1)).any() else np.nan,
        "npv": 1 - y[single & (pred == 0)].mean() if (single & (pred == 0)).any() else np.nan,
        "ruled_in_1": (single & (pred == 1))[y == 1].mean(), "ruled_out_0": (single & (pred == 0))[y == 0].mean(),
    }


class MaskedA4:
    """Evaluates A4 with an arbitrary feature mask imposed on fully observed arrays."""

    def __init__(self, s):
        self.s, self.net = s, export_numpy_net(s["a4"])
        self.cols = s["cons_cat"] + s["cons_num"]
        self.x = {k: transform_features(s["splits"][k], s["prep_cons"]) for k in s["splits"]}

    def logits(self, split, missing, idx=slice(None)):
        x = self.x[split]
        xn, xc, mn = x["x_num"][idx].copy(), x["x_cat"][idx, 0].copy(), x["m_num"][idx].copy()
        if missing[0]:
            xc[:] = 2
        for j, m in enumerate(missing[1:]):
            if m:
                xn[:, j], mn[:, j] = self.s["imp_scaled"][j], 1.0
        return self.net.logits(xn, xc, mn)

    def mask(self, missing_cols):
        return tuple(int(c in missing_cols) for c in self.cols)


def order_policy_models(a4, thr, alpha, seed):
    """For each measured-lab state, P(ordering lab j yields a one-label set), learned on Train."""
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(a4.s["y"]["train"]), 30000, replace=False))
    models, rates = {}, {}
    for have in LAB_SUBSETS:
        rest = [l for l in LABS if l not in have]
        if not rest:
            continue
        m = a4.mask(rest)
        z = a4.logits("train", m, idx)
        amb = prediction_sets(z, *thr[alpha][mask_key(m)]).sum(1) != 1
        feats = policy_features(a4, "train", m, z, idx)
        for lab in rest:
            m2 = a4.mask([l for l in rest if l != lab])
            ok = prediction_sets(a4.logits("train", m2, idx), *thr[alpha][mask_key(m2)]).sum(1) == 1
            rates[(have, lab)] = float(ok[amb].mean()) if amb.any() else 0.0
            if len(rest) > 1 and 0 < ok[amb].mean() < 1:
                models[(have, lab)] = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(feats[amb], ok[amb])
    return models, rates


def policy_features(a4, split, m, z, idx=slice(None)):
    x = a4.x[split]
    xn = np.where(np.array(m[1:], dtype=bool), 0.0, x["x_num"][idx])
    return np.hstack([x["x_cat"][idx], xn, z[:, None]])


def run_policy(a4, thr, alpha, start, choose, y):
    """Order labs one at a time until the conformal set has exactly one label or all labs are in."""
    n = len(y)
    z_all = {h: a4.logits("test", a4.mask([l for l in LABS if l not in h])) for h in LAB_SUBSETS}
    sets_all = {h: prediction_sets(z_all[h], *thr[alpha][mask_key(a4.mask([l for l in LABS if l not in h]))])
                for h in LAB_SUBSETS}
    have = [tuple(start)] * n
    ordered = np.zeros(n, dtype=int)
    for _ in range(len(LABS)):
        groups = {}
        for i in range(n):
            if len(have[i]) < 3 and sets_all[have[i]][i].sum() != 1:
                groups.setdefault(have[i], []).append(i)
        for h, ii in groups.items():
            ii = np.array(ii)
            rest = [l for l in LABS if l not in h]
            pick = choose(h, rest, ii, z_all[h])
            for i, lab in zip(ii, pick):
                have[i] = tuple(l for l in LABS if l in h or l == lab)
            ordered[ii] += 1
    final = np.array([sets_all[have[i]][i] for i in range(n)])
    return {**set_stats(final, y), "mean_tests_ordered": ordered.mean(),
            "no_further_test_rate": (ordered == 0).mean()}


def main():
    df = load_raw_dataset(DATA_PATH)
    cov_rows, mcar_rows, pol_rows, rate_rows, artifact = [], [], [], [], None
    for seed in SEEDS:
        s = load_seed(df, seed)
        a4, y = MaskedA4(s), s["y"]
        d = len(a4.cols)

        # Pattern-conditional thresholds for every one of the 2^d missingness patterns.
        thr = {a: {} for a in ALPHAS}
        for m in itertools.product((0, 1), repeat=d):
            zv = a4.logits("val", m)
            for a in ALPHAS:
                thr[a][mask_key(m)] = class_thresholds(zv, y["val"], a)
        clean_key = "0" * d

        # Part 1: missing-lab patterns, A4 and the paper baseline A0 (A0 has no postprandial glucose).
        for a in ALPHAS:
            for miss in LAB_SUBSETS:
                m = a4.mask(miss)
                z = a4.logits("test", m)
                for method, t in (("clean_calibrated", thr[a][clean_key]), ("pattern_calibrated", thr[a][mask_key(m)])):
                    cov_rows.append({"seed": seed, "model": "A4", "alpha": a, "missing": "+".join(miss) or "none",
                                     "method": method, **set_stats(prediction_sets(z, *t), y["test"])})
                if "glucose_postprandial" in miss:
                    continue
                prep = s["prep_base"]
                f0 = lambda k, cols: infer_base_logits(
                    s["a0"], transform_features(inject_targeted_missingness(s["splits"][k], list(cols)), prep), DEVICE)
                z0 = f0("test", miss)
                for method, t in (("clean_calibrated", class_thresholds(f0("val", ()), y["val"], a)),
                                  ("pattern_calibrated", class_thresholds(f0("val", miss), y["val"], a))):
                    cov_rows.append({"seed": seed, "model": "A0", "alpha": a, "missing": "+".join(miss) or "none",
                                     "method": method, **set_stats(prediction_sets(z0, *t), y["test"])})

        # Part 2: MCAR, each patient has their own pattern.
        for rate in (0.10, 0.20, 0.30):
            inp = build_corrupted_inputs(s["splits"]["test"], s["prep_cons"], mcar_rate=rate, seed=seed)
            z = a4.net.logits(inp["x_num"], inp["x_cat"], inp["m_num"])
            masks = np.hstack([inp["m_cat"], inp["m_num"]]).astype(int)
            for a in ALPHAS:
                tt = np.array([thr[a][mask_key(r)] for r in masks])
                for method, (t0, t1) in (("clean_calibrated", thr[a][clean_key]), ("pattern_calibrated", (tt[:, 0], tt[:, 1]))):
                    sets = prediction_sets(z, t0, t1)
                    n_miss = masks[:, [a4.cols.index(l) for l in LABS]].sum(1)
                    worst = min(sets[np.arange(len(z)), y["test"]][(n_miss == k) & (y["test"] == c)].mean()
                                for k in (0, 1, 2) for c in (0, 1))
                    mcar_rows.append({"seed": seed, "alpha": a, "rate": rate, "method": method,
                                      "worst_group_coverage": worst, **set_stats(sets, y["test"])})

        # Part 3: sequential ordering.
        for a in ALPHAS:
            models, rates = order_policy_models(a4, thr, a, seed)
            for (h, lab), v in rates.items():
                rate_rows.append({"seed": seed, "alpha": a, "have": "+".join(h) or "none", "order": lab, "resolution_rate": v})
            rng = np.random.default_rng(seed)

            def patient(h, rest, ii, z):
                if len(rest) == 1:
                    return [rest[0]] * len(ii)
                f = policy_features(a4, "test", a4.mask(rest), z)[ii]
                p = np.column_stack([models[(h, l)].predict_proba(f)[:, 1] if (h, l) in models
                                     else np.full(len(ii), rates[(h, l)]) for l in rest])
                return [rest[j] for j in p.argmax(1)]

            policies = {
                "random": lambda h, rest, ii, z: [rest[j] for j in rng.integers(0, len(rest), len(ii))],
                "pattern_level": lambda h, rest, ii, z: [max(rest, key=lambda l: rates[(h, l)])] * len(ii),
                "patient_level": patient,
            }
            for perm in itertools.permutations(LABS):
                policies["fixed:" + ">".join(perm)] = lambda h, rest, ii, z, perm=perm: [next(l for l in perm if l in rest)] * len(ii)
            for sname, start in MIN_LAB_STARTS.items():
                for pname, ch in policies.items():
                    pol_rows.append({"seed": seed, "alpha": a, "start": sname, "policy": pname,
                                     **run_policy(a4, thr, a, start, ch, y["test"])})
                full = set_stats(prediction_sets(a4.logits("test", a4.mask(())), *thr[a][clean_key]), y["test"])
                pol_rows.append({"seed": seed, "alpha": a, "start": sname, "policy": "order_everything", **full,
                                 "mean_tests_ordered": 3 - len(start), "no_further_test_rate": 0.0})
            s.setdefault("rates", {})[a] = rates

        if seed == 42:
            artifact = build_artifact(s, a4)
        print(f"[seed {seed}] done")

    save = lambda r, n: pd.DataFrame(r).to_csv(os.path.join(EXT_METRICS_DIR, n), index=False)
    save(cov_rows, "conformal_lab_patterns.csv"); save(mcar_rows, "conformal_mcar.csv")
    save(pol_rows, "conformal_test_ordering.csv"); save(rate_rows, "conformal_resolution_rates.csv")
    with open(os.path.join(REPO_ROOT, "backend", "models", "triage_artifact.json"), "w", encoding="utf-8") as f:
        json.dump(artifact, f)
    c = pd.DataFrame(cov_rows).groupby(["alpha", "model", "missing", "method"], sort=False).mean(numeric_only=True).drop(columns="seed")
    print(c.round(3).to_string())
    print(pd.DataFrame(mcar_rows).groupby(["alpha", "rate", "method"], sort=False).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    print(pd.DataFrame(pol_rows).groupby(["alpha", "start", "policy"], sort=False).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    print(pd.DataFrame(rate_rows).groupby(["alpha", "have", "order"], sort=False).mean(numeric_only=True).drop(columns="seed").round(3).to_string())


def build_artifact(s, a4):
    """Everything the API needs, as plain JSON (no pickle, no torch).

    Thresholds are stored at alpha / MAX_STAGES so that coverage still holds when a
    user follows the recommendation and re-submits (see run_sequential_coverage.py).
    """
    thr = {a: {} for a in ALPHAS}
    for m in itertools.product((0, 1), repeat=len(a4.cols)):
        zv = a4.logits("val", m)
        for a in ALPHAS:
            thr[a][mask_key(m)] = class_thresholds(zv, s["y"]["val"], a / MAX_STAGES)
    prep, cols = s["prep_cons"], a4.cols
    clean = a4.logits("val", a4.mask(()))
    temp = PostHocCalibrator("temperature").fit(clean, s["y"]["val"]).temperature
    res = {}
    for a in ALPHAS:
        res[f"{a:.2f}"] = {}
        for m in itertools.product((0, 1), repeat=len(cols)):
            missing = {c for c, v in zip(cols, m) if v}
            labs = [l for l in LABS if l in missing]
            if not labs:
                continue
            z = a4.logits("train", m, slice(0, 20000))
            amb = prediction_sets(z, *thr[a][mask_key(m)]).sum(1) != 1
            if not amb.any():
                continue
            out = {}
            for lab in labs:
                m2 = a4.mask(missing - {lab})
                ok = prediction_sets(a4.logits("train", m2, slice(0, 20000)), *thr[a][mask_key(m2)]).sum(1) == 1
                out[lab] = round(float(ok[amb].mean()), 4)
            res[f"{a:.2f}"][mask_key(m)] = out
    tr = s["splits"]["train"]
    return {
        "meta": {"model": "A4 robust TabTransformer (seed 42)", "calibration_n": len(s["y"]["val"]), "max_stages": MAX_STAGES,
                 "note": "Research demonstration on semi-synthetic data; not a medical device."},
        "cat_col": s["cons_cat"][0], "num_cols": s["cons_num"],
        "scaler_mean": prep["scaler"].mean_.tolist(), "scaler_scale": prep["scaler"].scale_.tolist(),
        "num_medians": [prep["num_medians"][c] for c in s["cons_num"]],
        "valid_ranges": {c: [float(tr[c].min()), float(tr[c].max())] for c in s["cons_num"]},
        "temperature": temp, "cat_table": a4.net.cat_table.tolist(),
        "mlp": [[w.tolist(), b.tolist()] for w, b in a4.net.weights],
        "thresholds": {f"{a:.2f}": {k: [float(v[0]), float(v[1])] for k, v in t.items()} for a, t in thr.items()},
        "resolution": res,
    }


if __name__ == "__main__":
    main()
