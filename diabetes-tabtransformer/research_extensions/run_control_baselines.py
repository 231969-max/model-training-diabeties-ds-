"""Stage 8: Is A4's robustness due to the TabTransformer, or to the training recipe?

A4 was previously compared only with classical models trained on CLEAN data. Here
the controls receive the same features and the same corruption augmentation:
  MLP_aug    A4 without the Transformer encoder (embedding fed straight to the MLP)
  LR_aug     logistic regression + missingness mask
  HGB_aug    histogram gradient boosting, native NaN handling
  HGB_clean  as HGB_aug but trained on clean data (isolates the augmentation)
  ADA_rule   HbA1c>=6.5 or FPG>=126 or PPG>=200 on whatever was measured
"""
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from triage_common import (  # noqa: E402
    DATA_PATH, DEVICE, EXT_METRICS_DIR, SEEDS, export_numpy_net, load_raw_dataset, load_seed, transform_features,
)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.utils import set_seed
from research_extensions.corruptions import build_corrupted_inputs
from research_extensions.metrics_calibration import PostHocCalibrator, compute_full_evaluation, mcnemar_test, sigmoid
from research_extensions.robust_model import (
    apply_batch_stochastic_corruption, infer_robust_logits, train_robust_tabtransformer,
)

SCENARIOS = {
    "clean": {}, "mcar_10": {"mcar_rate": 0.10}, "mcar_20": {"mcar_rate": 0.20}, "mcar_30": {"mcar_rate": 0.30},
    "drop_glucose_fasting": {"drop_cols": ["glucose_fasting"]}, "drop_hba1c": {"drop_cols": ["hba1c"]},
    "drop_glucose_and_hba1c": {"drop_cols": ["glucose_fasting", "hba1c"]},
    "noise_0.10": {"noise_sigma": 0.10}, "noise_0.25": {"noise_sigma": 0.25}, "noise_0.50": {"noise_sigma": 0.50},
    "mcar_20_noise_0.25": {"mcar_rate": 0.20, "noise_sigma": 0.25},
}
N_AUG_COPIES = 5
RULE = {"hba1c": 6.5, "glucose_fasting": 126.0, "glucose_postprandial": 200.0}


class NoTransformerNet(nn.Module):
    """A4 with the Transformer encoder deleted; everything else identical."""

    def __init__(self, card: int, n_num: int):
        super().__init__()
        self.emb = nn.Embedding(card, 32)
        self.mlp = nn.Sequential(
            nn.Linear(32 + 2 * n_num, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1),
        )

    def forward(self, x_num, x_cat, m_num=None):
        return self.mlp(torch.cat([self.emb(x_cat[:, 0]), x_num, m_num], dim=1)).squeeze(-1)


def tree_design(inp):
    """Standardised values with NaN where missing; gradient boosting routes NaN natively."""
    x = np.where(inp["m_num"] > 0, np.nan, inp["x_num"]).astype(np.float32)
    c = np.where(inp["x_cat"][:, :1] == 2, np.nan, inp["x_cat"][:, :1]).astype(np.float32)
    return np.hstack([c, x])


def linear_design(inp):
    return np.hstack([np.eye(3)[inp["x_cat"][:, 0]], inp["x_num"], inp["m_num"]])


def main():
    df = load_raw_dataset(DATA_PATH)
    ref = pd.read_csv(os.path.join(EXT_METRICS_DIR, "multiseed_a0_vs_a4_per_seed.csv"))
    rows, tests, facts = [], {}, {}
    for seed in SEEDS:
        s = load_seed(df, seed)
        prep, y = s["prep_cons"], s["y"]
        tr, va = (transform_features(s["splits"][k], prep) for k in ("train", "val"))
        key_idx = [s["cons_num"].index(c) for c in ("hba1c", "glucose_fasting", "glucose_postprandial")]
        miss_ids = [prep["missing_cat_ids"][c] for c in s["cons_cat"]]

        set_seed(seed)
        mlp = NoTransformerNet(prep["cat_cardinalities"][0], len(s["cons_num"]))
        ckpt = os.path.join(os.environ.get("TMP", "."), f"mlp_aug_{seed}.pt")
        print(f"[seed {seed}] training MLP_aug")
        train_robust_tabtransformer(mlp, tr, y["train"], va, y["val"], miss_ids, s["imp_scaled"], key_idx,
                                    stochastic_corruption=True, save_path=ckpt, num_epochs=15, device=DEVICE)

        set_seed(seed)
        parts = []
        for _ in range(N_AUG_COPIES):
            xn, xc, mn = apply_batch_stochastic_corruption(
                torch.tensor(tr["x_num"]), torch.tensor(tr["x_cat"]), torch.tensor(tr["m_num"]), miss_ids,
                torch.tensor(s["imp_scaled"]), key_idx)
            parts.append({"x_num": xn.numpy(), "x_cat": xc.numpy(), "m_num": mn.numpy()})
        aug = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        y_aug = np.tile(y["train"], N_AUG_COPIES)
        hgb_aug = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, early_stopping=True,
                                                 random_state=seed).fit(tree_design(aug), y_aug)
        hgb_clean = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, early_stopping=True,
                                                   random_state=seed).fit(tree_design(tr), y["train"])
        lr_aug = LogisticRegression(max_iter=1000).fit(linear_design(aug), y_aug)

        models = {
            "A4": lambda i: infer_robust_logits(s["a4"], i["x_num"], i["x_cat"], i["m_num"], DEVICE),
            "MLP_aug": lambda i: infer_robust_logits(mlp, i["x_num"], i["x_cat"], i["m_num"], DEVICE),
            "HGB_aug": lambda i: hgb_aug.decision_function(tree_design(i)),
            "HGB_clean": lambda i: hgb_clean.decision_function(tree_design(i)),
            "LR_aug": lambda i: lr_aug.decision_function(linear_design(i)),
        }
        cals = {n: PostHocCalibrator("temperature").fit(f(va), y["val"]) for n, f in models.items()}

        net = export_numpy_net(s["a4"])
        te = transform_features(s["splits"]["test"], prep)
        gap = np.abs(net.logits(te["x_num"], te["x_cat"], te["m_num"]) - models["A4"](te)).max()
        enc = sum(p.numel() for p in s["a4"].transformer_encoder.parameters())
        tot = sum(p.numel() for p in s["a4"].parameters())
        facts[f"seed_{seed}"] = {"max_abs_logit_gap_table_vs_transformer": float(gap),
                                 "encoder_params": enc, "total_params": tot}

        for sc, kw in SCENARIOS.items():
            inp = build_corrupted_inputs(s["splits"]["test"], prep, seed=seed, **kw)
            preds = {}
            for n, f in models.items():
                z = f(inp)
                ev = compute_full_evaluation(y["test"], cals[n].predict_proba(z))
                ev["roc_auc"] = float(roc_auc_score(y["test"], z))
                preds[n] = (z >= 0).astype(int)
                rows.append({"seed": seed, "model": n, "scenario": sc,
                             **{k: ev[k] for k in ("accuracy", "recall_1", "recall_0", "f1_1", "roc_auc", "brier_score", "ece")}})
                if n == "A4":
                    r = ref[(ref.seed == seed) & (ref.scenario == sc) & (ref.model == "A4_RobustCons_ValCal_0.50")].iloc[0]
                    # Same checkpoint as the published run. The earlier evaluator clipped probabilities at
                    # 1 - 1e-7, which ties saturated predictions, so AUCs differ by <0.002 under heavy noise.
                    assert abs(r.roc_auc - ev["roc_auc"]) < 2e-3, (seed, sc, r.roc_auc, ev["roc_auc"])
            raw = inp["x_num"] * prep["scaler"].scale_ + prep["scaler"].mean_
            rule = np.zeros(len(raw), dtype=bool)
            for c, thr in RULE.items():
                j = s["cons_num"].index(c)
                rule |= (inp["m_num"][:, j] == 0) & (raw[:, j] >= thr - 1e-3)
            preds["ADA_rule"] = rule.astype(int)
            yt = y["test"]
            rows.append({"seed": seed, "model": "ADA_rule", "scenario": sc, "accuracy": float((rule == yt).mean()),
                         "recall_1": float(rule[yt == 1].mean()), "recall_0": float((~rule[yt == 0]).mean())})
            tests[f"seed_{seed}/{sc}"] = {n: mcnemar_test(yt, preds["A4"], p) for n, p in preds.items() if n != "A4"}
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(EXT_METRICS_DIR, "controls_per_seed.csv"), index=False)
    agg = out.drop(columns="seed").groupby(["scenario", "model"], sort=False).agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(os.path.join(EXT_METRICS_DIR, "controls_summary.csv"), index=False)
    with open(os.path.join(EXT_METRICS_DIR, "controls_facts_mcnemar.json"), "w") as f:
        json.dump({"encoder_tabulation": facts, "mcnemar_vs_A4": tests}, f, indent=2)
    print(json.dumps(facts, indent=1))
    for m in ("accuracy_mean", "roc_auc_mean", "ece_mean"):
        print(m); print(agg[m].unstack().round(4).loc[list(SCENARIOS)].to_string())


if __name__ == "__main__":
    main()
