"""Stage 11: decision intervals for the missing test ("what result would settle it?").

For every test patient the triage cannot decide, scan the recommended missing lab
over its valid range (other missing labs stay missing) and record which result
would give low risk / no decision / diabetes likely under the conformal thresholds
of the pattern the record would then have. Thresholds use the served stage level
alpha / MAX_STAGES, so the intervals are those the API returns.

Reported per entry state: share of deferred patients with a reachable low-risk or
high-risk region, the learned cut-offs next to the ADA cut-offs, whether the decision
is monotone in the lab value, and where the true (held-back) lab value lands.
"""
import os

import numpy as np
import pandas as pd

from triage_common import DATA_PATH, EXT_METRICS_DIR, SEEDS, load_raw_dataset, load_seed
from run_conformal_triage import MAX_STAGES, MaskedA4
from triage_core import ADA_CUTOFF, LAB_STEP, LABS, class_thresholds, decisions_from_sets, prediction_sets

STATES = {  # measured labs at entry -> lab the engine recommends next (Stage 9 order)
    "no_labs": ((), "hba1c"),
    "fasting_only": (("glucose_fasting",), "hba1c"),
    "hba1c_only": (("hba1c",), "glucose_fasting"),
    "hba1c_fasting": (("hba1c", "glucose_fasting"), "glucose_postprandial"),
}
ORDER = {"low_risk": 0, "defer": 1, "high_risk": 2}


def scan(a4, idx, missing_now, lab, grid, thr):
    """Decision for each (patient, grid value): array [len(idx), len(grid)] of strings."""
    s, x = a4.s, a4.x["test"]
    j = s["cons_num"].index(lab)
    sc = s["prep_cons"]["scaler"]
    xn, xc, mn = x["x_num"][idx].copy(), x["x_cat"][idx, 0].copy(), x["m_num"][idx].copy()
    for c in missing_now:
        k = s["cons_num"].index(c)
        xn[:, k], mn[:, k] = s["imp_scaled"][k], 1.0
    n, g = len(idx), len(grid)
    xn = np.repeat(xn, g, axis=0)
    mn = np.repeat(mn, g, axis=0)
    xn[:, j] = np.tile((grid - sc.mean_[j]) / sc.scale_[j], n)
    mn[:, j] = 0.0
    z = a4.net.logits(xn, np.repeat(xc, g), mn)
    return decisions_from_sets(prediction_sets(z, *thr)).reshape(n, g)


def main():
    df = load_raw_dataset(DATA_PATH)
    rows, cut_rows = [], []
    for seed in SEEDS:
        s = load_seed(df, seed)
        a4, yv, yt = MaskedA4(s), s["y"]["val"], s["y"]["test"]
        tr, te = s["splits"]["train"], s["splits"]["test"]
        for alpha in (0.05, 0.10):
            level = alpha / MAX_STAGES
            for state, (have, lab) in STATES.items():
                miss_now = [l for l in LABS if l not in have]
                miss_after = [l for l in miss_now if l != lab]
                m_now, m_after = a4.mask(miss_now), a4.mask(miss_after)
                sets_now = prediction_sets(a4.logits("test", m_now), *class_thresholds(a4.logits("val", m_now), yv, level))
                thr_after = class_thresholds(a4.logits("val", m_after), yv, level)
                deferred = np.where(sets_now.sum(1) != 1)[0]
                step = LAB_STEP[lab]
                lo, hi = float(tr[lab].min()), float(tr[lab].max())
                grid = np.round(np.arange(np.ceil(lo / step) * step, hi + step / 2, step), 4)
                dec = np.concatenate([scan(a4, deferred[i:i + 2000], miss_after, lab, grid, thr_after)
                                      for i in range(0, len(deferred), 2000)])
                code = np.vectorize(ORDER.get)(dec)
                has_high, has_low = (code == 2).any(1), (code == 0).any(1)
                high_cut = np.where(has_high, grid[np.argmax(code == 2, axis=1)], np.nan)
                low_cut = np.where(has_low, grid[len(grid) - 1 - np.argmax((code == 0)[:, ::-1], axis=1)], np.nan)
                monotone = (np.diff(code, axis=1) >= 0).all(1)
                # Where the held-back true value lands, and a check against actually entering it.
                true = te[lab].to_numpy()[deferred]
                gi = np.clip(np.round((true - grid[0]) / step).astype(int), 0, len(grid) - 1)
                land = dec[np.arange(len(deferred)), gi]
                actual = prediction_sets(a4.logits("test", m_after, deferred), *thr_after)
                actual = decisions_from_sets(actual)
                y = yt[deferred]
                hi_mask, lo_mask = land == "high_risk", land == "low_risk"
                rows.append({
                    "seed": seed, "alpha": alpha, "stage_level": level, "state": state, "test": lab,
                    "deferred_rate": len(deferred) / len(yt), "n_deferred": len(deferred),
                    "has_high_region": has_high.mean(), "has_low_region": has_low.mean(),
                    "has_neither": (~has_high & ~has_low).mean(), "monotone": monotone.mean(),
                    "high_cut_median": np.nanmedian(high_cut), "high_cut_p05": np.nanpercentile(high_cut, 5),
                    "high_cut_p95": np.nanpercentile(high_cut, 95),
                    "low_cut_median": np.nanmedian(low_cut) if has_low.any() else np.nan,
                    "ada_cutoff": ADA_CUTOFF[lab],
                    "land_high": hi_mask.mean(), "land_low": lo_mask.mean(), "land_gap": (land == "defer").mean(),
                    "ppv_if_high": y[hi_mask].mean() if hi_mask.any() else np.nan,
                    "npv_if_low": 1 - y[lo_mask].mean() if lo_mask.any() else np.nan,
                    "no_low_region_share_diabetic": y[~has_low].mean() if (~has_low).any() else np.nan,
                    "agreement_with_resubmission": (land == actual).mean(),
                })
                if seed == 42 and alpha == 0.10:
                    cut_rows += [{"state": state, "test": lab, "high_cut": h, "low_cut": l, "y": yy}
                                 for h, l, yy in zip(high_cut, low_cut, y)]
            print(f"[seed {seed} alpha {alpha}] done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(EXT_METRICS_DIR, "decision_intervals.csv"), index=False)
    pd.DataFrame(cut_rows).to_csv(os.path.join(EXT_METRICS_DIR, "decision_interval_cutoffs_seed42.csv"), index=False)
    cols = ["deferred_rate", "has_high_region", "has_low_region", "has_neither", "monotone", "high_cut_median",
            "high_cut_p05", "high_cut_p95", "low_cut_median", "ada_cutoff", "land_high", "land_low", "land_gap",
            "ppv_if_high", "npv_if_low", "agreement_with_resubmission"]
    print(out.groupby(["alpha", "state"], sort=False)[cols].mean().round(3).T.to_string())


if __name__ == "__main__":
    main()
