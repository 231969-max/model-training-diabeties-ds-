"""Stage 13: triage when clinicians, not chance, decide which labs exist (MAR ordering).

Stages 9-10 calibrate a pattern by imposing it on every validation patient, which
assumes the patients who arrive with that pattern look like everyone else (MCAR).
In practice HbA1c is ordered *because* fasting glucose looked high, so a patient
who arrives without HbA1c is typically one whose glucose looked normal.

Simulated ordering (depends only on values that are observed, i.e. MAR):
  fasting glucose  p = sigmoid(1.0 + 0.5 z_age + 0.5 z_bmi)
  HbA1c            with FPG: p = sigmoid(-1.5 + 0.15 (FPG - 105)); without: sigmoid(-0.5 + 0.8 famhx + 0.5 z_bmi)
  postprandial     p = 0.5 if 100 <= FPG < 126 and HbA1c not >= 6.5, else 0.05

Thresholds per entry pattern m, label-conditional:
  imposed   m imposed on all Val patients (what Stages 9-10 and the API do)
  weighted  same, each Val patient weighted by pi_m(x_obs) = P(pattern m | observed values),
            estimated on the TRAIN split's order log without labels (Tibshirani et al. 2019
            covariate-shift conformal; MAR makes the shift a covariate shift)
  oracle    only Val patients who really arrived with pattern m (needs labelled deployment data)
Evaluated one-shot at entry and end-to-end along the HbA1c > FPG > PPG path at alpha/K.
"""
import itertools
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from triage_common import DATA_PATH, EXT_METRICS_DIR, SEEDS, load_raw_dataset, load_seed
from run_conformal_triage import MaskedA4
from triage_core import LABS

SUBSETS = [tuple(l for l in LABS if l in c) for r in range(4) for c in itertools.combinations(LABS, r)]
PATH = LABS  # fixed order learned in Stage 9
MIN_CLASS_N = 50
sig = lambda v: 1.0 / (1.0 + np.exp(-v))


def simulate_orders(df, rng, ref):
    za = (df["age"].to_numpy() - ref["age"][0]) / ref["age"][1]
    zb = (df["bmi"].to_numpy() - ref["bmi"][0]) / ref["bmi"][1]
    fam = df["family_history_diabetes"].to_numpy()
    fpg, a1c = df["glucose_fasting"].to_numpy(), df["hba1c"].to_numpy()
    n = len(df)
    has_f = rng.random(n) < sig(1.0 + 0.5 * za + 0.5 * zb)
    p_a = np.where(has_f, sig(-1.5 + 0.15 * (fpg - 105)), sig(-0.5 + 0.8 * fam + 0.5 * zb))
    has_a = rng.random(n) < p_a
    p_p = np.where(has_f & (fpg >= 100) & (fpg < 126) & ~(has_a & (a1c >= 6.5)), 0.5, 0.05)
    has_p = rng.random(n) < p_p
    have = {"hba1c": has_a, "glucose_fasting": has_f, "glucose_postprandial": has_p}
    return np.array([tuple(l for l in LABS if have[l][i]) for i in range(n)], dtype=object)


def weighted_quantile(scores, w, w_test, alpha):
    """Per test point: smallest s with sum_{s_i<=s} w_i >= (1-alpha)(sum w + w_test); +inf if none."""
    o = np.argsort(scores)
    s, cw = scores[o], np.cumsum(w[o])
    k = np.searchsorted(cw, (1 - alpha) * (cw[-1] + w_test), side="left")
    return np.where(k < len(s), s[np.minimum(k, len(s) - 1)], np.inf)


def thresholds(z, y, alpha, w=None, w_test=None, n_test=1):
    """Label-conditional thresholds (t0, t1) per test point; unweighted when w is None."""
    if w is None:
        w, w_test = np.ones(len(z)), np.ones(n_test)
    t0 = weighted_quantile(z[y == 0], w[y == 0], w_test, alpha)
    t1 = -weighted_quantile(-z[y == 1], w[y == 1], w_test, alpha)
    return t0, t1


def stats(sets, y, tests=None):
    single = sets.sum(1) == 1
    cov = sets[np.arange(len(y)), y]
    r = {"n": len(y), "n_1": int(y.sum()), "coverage_0": cov[y == 0].mean() if (y == 0).any() else np.nan,
         "coverage_1": cov[y == 1].mean() if (y == 1).any() else np.nan, "decided_rate": single.mean()}
    if tests is not None:
        r["mean_tests_ordered"] = tests.mean()
    return r


def main():
    df = load_raw_dataset(DATA_PATH)
    ref = {c: (df[c].mean(), df[c].std()) for c in ("age", "bmi")}
    rows = []
    for seed in SEEDS:
        s = load_seed(df, seed)
        a4, sp = MaskedA4(s), s["splits"]
        yv, yt = s["y"]["val"], s["y"]["test"]
        rng = np.random.default_rng(seed + 7)
        pat = {k: simulate_orders(sp[k], rng, ref) for k in ("train", "val", "test")}
        z = {k: {h: a4.logits(k, a4.mask([l for l in LABS if l not in h])) for h in SUBSETS} for k in ("val", "test")}
        non_lab = [c for c in s["cons_cat"] + s["cons_num"] if c not in LABS]
        prop = {}
        for h in SUBSETS:  # P(arrive with exactly h | values observed under h), fitted without labels
            cols = non_lab + list(h)
            target = np.array([p == h for p in pat["train"]])
            clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(sp["train"][cols], target)
            prop[h] = {k: np.clip(clf.predict_proba(sp[k][cols])[:, 1], 1e-3, 1) for k in ("val", "test")}
        for h in SUBSETS:
            it = np.where(np.array([p == h for p in pat["test"]]))[0]
            iv = np.where(np.array([p == h for p in pat["val"]]))[0]
            if len(it) == 0:
                continue
            path = [h] + [tuple(l for l in LABS if l in h or l in PATH[:k]) for k in range(1, 4)]
            path = list(dict.fromkeys(path))  # stages actually on the path from h
            for alpha in (0.05, 0.10):
                for mode, K in (("entry_only", 1), ("sequential", len(path))):
                    stages = path[:1] if mode == "entry_only" else path
                    lv = alpha / K
                    for method in ("imposed", "weighted", "oracle"):
                        sets_k = []
                        for st in stages:
                            zt = z["test"][st][it]
                            if method == "imposed":
                                t = thresholds(z["val"][st], yv, lv, n_test=len(it))
                            elif method == "weighted":
                                t = thresholds(z["val"][st], yv, lv, prop[h]["val"], prop[h]["test"][it])
                            else:
                                t = thresholds(z["val"][st][iv], yv[iv], lv, n_test=len(it))
                            sets_k.append(np.stack([zt <= t[0], zt >= t[1]], axis=1))
                        stop = np.full(len(it), len(sets_k) - 1)
                        for k in range(len(sets_k) - 1, -1, -1):
                            stop[sets_k[k].sum(1) == 1] = k
                        final = np.stack(sets_k)[stop, np.arange(len(it))]
                        tests = np.array([len(set(stages[k]) - set(h)) for k in stop])
                        rows.append({"seed": seed, "alpha": alpha, "entry": "+".join(h) or "none", "mode": mode,
                                     "method": method, "share_of_patients": len(it) / len(yt), "n_val_oracle": len(iv),
                                     **stats(final, yt[it], tests if mode == "sequential" else None)})
        print(f"[seed {seed}] done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(EXT_METRICS_DIR, "informative_missingness.csv"), index=False)
    g = out.groupby(["alpha", "mode", "entry", "method"], sort=False).mean(numeric_only=True).drop(columns="seed")
    print(g.round(3).to_string())
    ok = out[(out.n_1 >= MIN_CLASS_N) & (out.n - out.n_1 >= MIN_CLASS_N)]
    worst = ok.groupby(["seed", "alpha", "mode", "method"]).agg(worst_cov_1=("coverage_1", "min"), worst_cov_0=("coverage_0", "min"))
    print(worst.groupby(["alpha", "mode", "method"]).mean().round(3).to_string())


if __name__ == "__main__":
    main()
