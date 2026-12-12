"""Stage 10: repairing coverage under sequential test ordering.

Stopping as soon as a set has one label is optional stopping: each stage is valid
at 1-alpha, but the stage at which we stop is chosen by looking at the sets.
  naive        every stage uses alpha (what run_conformal_triage.py part 3 does)
  union_bound  every stage uses alpha/K, K = number of stages on the path.
               P(y not in final set) <= sum of stage errors <= alpha (guaranteed,
               given exchangeability and a path fixed before seeing Val/Test)
  tuned        stage level chosen on held-out half of Val (empirical, no guarantee)
The path (HbA1c -> fasting -> postprandial glucose) was learned on Train.
"""
import os

import numpy as np
import pandas as pd

from triage_common import DATA_PATH, EXT_METRICS_DIR, SEEDS, load_raw_dataset, load_seed
from run_conformal_triage import MaskedA4, set_stats
from triage_core import LABS, class_thresholds, prediction_sets

PATHS = {"no_labs": [(), ("hba1c",), ("hba1c", "glucose_fasting"), tuple(LABS)],
         "fasting_glucose_only": [("glucose_fasting",), ("hba1c", "glucose_fasting"), tuple(LABS)]}
GRID = np.round(np.arange(0.005, 0.1001, 0.0025), 4)


def follow(z_stage, thr, y):
    """Final sets and number of tests ordered when following the path stage by stage."""
    sets = [prediction_sets(z, *t) for z, t in zip(z_stage, thr)]
    stop = np.full(len(y), len(sets) - 1)
    for k in range(len(sets) - 1, -1, -1):
        stop[sets[k].sum(1) == 1] = k
    final = np.stack(sets)[stop, np.arange(len(y))]
    return final, stop


def main():
    df = load_raw_dataset(DATA_PATH)
    rows = []
    for seed in SEEDS:
        s = load_seed(df, seed)
        a4, yv, yt = MaskedA4(s), s["y"]["val"], s["y"]["test"]
        half = np.random.default_rng(seed).permutation(len(yv))
        ia, ib = half[: len(yv) // 2], half[len(yv) // 2:]
        for sname, path in PATHS.items():
            masks = [a4.mask([l for l in LABS if l not in h]) for h in path]
            zv = [a4.logits("val", m) for m in masks]
            zt = [a4.logits("test", m) for m in masks]
            for alpha in (0.05, 0.10):
                levels = {"naive": alpha, "union_bound": alpha / len(path)}
                best = GRID[0]
                for g in GRID[GRID <= alpha]:
                    thr = [class_thresholds(z[ia], yv[ia], g) for z in zv]
                    st = set_stats(follow([z[ib] for z in zv], thr, yv[ib])[0], yv[ib])
                    if min(st["coverage_0"], st["coverage_1"]) >= 1 - alpha:
                        best = g
                levels["tuned"] = float(best)
                for method, lv in levels.items():
                    use = ia if method == "tuned" else slice(None)
                    thr = [class_thresholds(z[use], yv[use], lv) for z in zv]
                    final, stop = follow(zt, thr, yt)
                    rows.append({"seed": seed, "start": sname, "alpha": alpha, "method": method, "stage_level": lv,
                                 **set_stats(final, yt), "mean_tests_ordered": stop.mean(),
                                 "no_further_test_rate": (stop == 0).mean(), "max_tests": len(path) - 1})
                full = set_stats(prediction_sets(zt[-1], *class_thresholds(zv[-1], yv, alpha)), yt)
                rows.append({"seed": seed, "start": sname, "alpha": alpha, "method": "order_everything", "stage_level": alpha,
                             **full, "mean_tests_ordered": len(path) - 1, "no_further_test_rate": 0, "max_tests": len(path) - 1})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(EXT_METRICS_DIR, "conformal_sequential.csv"), index=False)
    print(out.groupby(["alpha", "start", "method"], sort=False).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    print(out.groupby(["alpha", "start", "method"], sort=False)[["coverage", "coverage_0", "coverage_1", "decided_rate", "mean_tests_ordered"]].std().round(4).to_string())


if __name__ == "__main__":
    main()
