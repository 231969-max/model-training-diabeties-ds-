"""Stage 12: a tabular foundation model as an extra control (TabPFN v2, CPU).

TabPFN handles missing values natively and is not trained on our data: the
training rows are given as context at prediction time. Two contexts:
  TabPFN_clean  3000 clean training rows (NaN-native, no augmentation)
  TabPFN_aug    3000 rows drawn from the same corruption-augmented pool as HGB_aug
CPU inference costs ~30 ms per patient, so every model here is scored on the same
fixed random subsample of 2000 test patients per seed (A4 and HGB_aug included,
so the comparison is paired). TabPFN-2.5 weights need a licence login, so the
openly downloadable v2 weights are used.
"""
import os

os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from tabpfn import TabPFNClassifier

from triage_common import DATA_PATH, DEVICE, EXT_METRICS_DIR, SEEDS, load_raw_dataset, load_seed, transform_features
from run_control_baselines import N_AUG_COPIES, SCENARIOS, tree_design
from research_extensions.corruptions import build_corrupted_inputs
from research_extensions.metrics_calibration import mcnemar_test
from research_extensions.robust_model import apply_batch_stochastic_corruption, infer_robust_logits
from src.utils import set_seed

N_CONTEXT, N_TEST = 3000, 2000


def subset(inp, idx):
    return {k: v[idx] for k, v in inp.items()}


def main():
    df = load_raw_dataset(DATA_PATH)
    rows = []
    for seed in SEEDS:
        s = load_seed(df, seed)
        prep, y = s["prep_cons"], s["y"]
        tr = transform_features(s["splits"]["train"], prep)
        key_idx = [s["cons_num"].index(c) for c in ("hba1c", "glucose_fasting", "glucose_postprandial")]
        miss_ids = [prep["missing_cat_ids"][c] for c in s["cons_cat"]]
        set_seed(seed)
        parts = []
        for _ in range(N_AUG_COPIES):
            xn, xc, mn = apply_batch_stochastic_corruption(
                torch.tensor(tr["x_num"]), torch.tensor(tr["x_cat"]), torch.tensor(tr["m_num"]), miss_ids,
                torch.tensor(s["imp_scaled"]), key_idx)
            parts.append({"x_num": xn.numpy(), "x_cat": xc.numpy(), "m_num": mn.numpy()})
        aug = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        y_aug = np.tile(y["train"], N_AUG_COPIES)
        hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, early_stopping=True,
                                             random_state=seed).fit(tree_design(aug), y_aug)

        rng = np.random.default_rng(seed)
        ic = rng.choice(len(y["train"]), N_CONTEXT, replace=False)
        ia = rng.choice(len(y_aug), N_CONTEXT, replace=False)
        it = np.sort(rng.choice(len(y["test"]), N_TEST, replace=False))
        pfn = {}
        for name, (X, yy) in {"TabPFN_clean": (tree_design(subset(tr, ic)), y["train"][ic]),
                              "TabPFN_aug": (tree_design(subset(aug, ia)), y_aug[ia])}.items():
            m = TabPFNClassifier.create_default_for_version("v2", device="cpu", ignore_pretraining_limits=True,
                                                            n_estimators=4, random_state=seed)
            pfn[name] = m.fit(X, yy)
        yt = y["test"][it]
        for sc, kw in SCENARIOS.items():
            inp = subset(build_corrupted_inputs(s["splits"]["test"], prep, seed=seed, **kw), it)
            scores = {
                "A4": infer_robust_logits(s["a4"], inp["x_num"], inp["x_cat"], inp["m_num"], DEVICE),
                "HGB_aug": hgb.decision_function(tree_design(inp)),
                **{n: m.predict_proba(tree_design(inp))[:, 1] for n, m in pfn.items()},
            }
            thr = {"A4": 0.0, "HGB_aug": 0.0, "TabPFN_clean": 0.5, "TabPFN_aug": 0.5}
            preds = {n: (z >= thr[n]).astype(int) for n, z in scores.items()}
            for n, z in scores.items():
                p = mcnemar_test(yt, preds["A4"], preds[n]) if n != "A4" else {}
                rows.append({"seed": seed, "scenario": sc, "model": n, "n_test": N_TEST,
                             "accuracy": float((preds[n] == yt).mean()), "roc_auc": float(roc_auc_score(yt, z)),
                             "recall_1": float(preds[n][yt == 1].mean()), "recall_0": float(1 - preds[n][yt == 0].mean()),
                             "mcnemar_p_vs_A4": p.get("p_value", np.nan)})
            print(f"[seed {seed}] {sc}: " + ", ".join(f"{n} {r['accuracy']:.4f}" for n, r in
                                                       ((r["model"], r) for r in rows[-4:])), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(EXT_METRICS_DIR, "tabpfn_control.csv"), index=False)
    print(out.groupby(["scenario", "model"], sort=False)[["accuracy", "roc_auc"]].mean().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
