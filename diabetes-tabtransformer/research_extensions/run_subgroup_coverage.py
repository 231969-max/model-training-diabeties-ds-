"""Stage 14: does the coverage guarantee hold for every sex and ethnic group?

Neither gender nor ethnicity is a model input, so the pattern-calibrated sets of
Stage 9 promise coverage on average over groups only. For every missing-lab
pattern, label and group we measure test coverage with
  pattern     thresholds per (pattern, label), as served
  mondrian    thresholds per (pattern, label, group), calibrated on Val
              (equalised coverage, Romano et al. 2020)
Groups with fewer than MIN_N calibration patients of a label are reported but
not used for the worst-group summary.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import binom

from triage_common import DATA_PATH, EXT_METRICS_DIR, SEEDS, load_raw_dataset, load_seed
from run_conformal_triage import LAB_SUBSETS, MaskedA4
from triage_core import class_thresholds, prediction_sets

ATTRS = ("gender", "ethnicity")
MIN_N = 100


def main():
    df = load_raw_dataset(DATA_PATH)
    rows = []
    for seed in SEEDS:
        s = load_seed(df, seed)
        a4, yv, yt = MaskedA4(s), s["y"]["val"], s["y"]["test"]
        for miss in LAB_SUBSETS:
            m = a4.mask(miss)
            zv, zt = a4.logits("val", m), a4.logits("test", m)
            for alpha in (0.05, 0.10):
                base = prediction_sets(zt, *class_thresholds(zv, yv, alpha))
                for attr in ATTRS:
                    gv, gt = s["splits"]["val"][attr].to_numpy(), s["splits"]["test"][attr].to_numpy()
                    mond = np.zeros_like(base)
                    for g in np.unique(gt):
                        mond[gt == g] = prediction_sets(zt[gt == g], *class_thresholds(zv[gv == g], yv[gv == g], alpha))
                    for g in np.unique(gt):
                        for method, sets in (("pattern", base), ("mondrian", mond)):
                            for c in (0, 1):
                                sel = (gt == g) & (yt == c)
                                rows.append({"seed": seed, "alpha": alpha, "missing": "+".join(miss) or "none",
                                             "attribute": attr, "group": g, "label": c, "method": method,
                                             "n_val": int(((gv == g) & (yv == c)).sum()), "n_test": int(sel.sum()),
                                             "coverage": sets[sel, c].mean(),
                                             "decided_rate": (sets[gt == g].sum(1) == 1).mean()})
        print(f"[seed {seed}] done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(EXT_METRICS_DIR, "subgroup_coverage.csv"), index=False)
    ok = out[out.n_val >= MIN_N]
    worst = ok.groupby(["seed", "alpha", "attribute", "method", "missing", "label"]).coverage.agg(["min", "max"])
    worst["gap"] = worst["max"] - worst["min"]
    summ = worst.groupby(["alpha", "attribute", "method"]).agg(worst_group=("min", "min"), mean_worst=("min", "mean"),
                                                                max_gap=("gap", "max"), mean_gap=("gap", "mean"))
    print(summ.round(3).to_string())
    # Is any cell's shortfall more than sampling noise? One-sided binomial test of coverage < 1 - alpha,
    # Benjamini-Hochberg over all served (pattern-method) cells.
    cell = out[out.method == "pattern"].copy()
    k = np.round(cell.coverage * cell.n_test)
    cell["p_under"] = binom.cdf(k, cell.n_test, 1 - cell.alpha)
    p = np.sort(cell.p_under.to_numpy()); m = len(p)
    bh = p <= 0.05 * np.arange(1, m + 1) / m
    n_sig = int(np.max(np.where(bh)[0]) + 1) if bh.any() else 0
    print(f"cells: {m}, nominal p<0.05: {(cell.p_under < 0.05).sum()}, BH-significant under-coverage: {n_sig}")
    cell.to_csv(os.path.join(EXT_METRICS_DIR, "subgroup_coverage_tests.csv"), index=False)
    print(out[(out.alpha == 0.10) & (out.method == "pattern")].groupby(["attribute", "group", "label"])
          [["coverage", "n_val"]].agg({"coverage": ["mean", "min"], "n_val": "mean"}).round(3).to_string())


if __name__ == "__main__":
    main()
