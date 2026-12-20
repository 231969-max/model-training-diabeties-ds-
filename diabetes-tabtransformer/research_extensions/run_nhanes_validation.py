"""Stage 15: external validation on real NHANES data with real missing labs.

Cohort   NHANES 2011-12, 2013-14, 2015-16; examined adults >= 20 in the morning fasting
         subsample (fasting glucose measured) with HbA1c, not pregnant.
Label    total diabetes (CDC surveillance definition): self-reported diagnosis, or
         HbA1c >= 6.5 %, or fasting glucose >= 126 mg/dL. Every part is observed for every
         cohort member. The 2-h OGTT is NOT part of the label, so the label does not depend
         on whether the OGTT was done (no verification bias).
Real missingness  the OGTT was not given to people on insulin / diabetes medication and some
         others, so it is missing far more often for diabetics; covariates (BMI, BP, activity,
         family history) are missing as recorded. Further lab loss is imposed per scenario.
Models   A4_transfer  the deployed seed-42 Kaggle model, frozen (inputs clipped to Kaggle ranges)
         HGB_aug      gradient boosting trained on NHANES with the same lab-drop augmentation
Conformal thresholds, label-conditional, per real OGTT pattern (present / absent):
         kaggle    Kaggle validation thresholds for the record's pattern (A4 only, pure transfer)
         marginal  one threshold pair over all NHANES Val patients
         imposed   OGTT-absent pattern calibrated by masking the OGTT for every Val patient (MCAR view)
         real      Val patients who really are in that pattern (mask-conditional)
Survey weights are not used: numbers describe this sample, not the US population.
The cohort is small (~1850 test patients per split, ~240 in the smallest coverage cell), so
results are averaged over N_SPLITS repeated random 50/25/25 splits (split-to-split SD of a
cell's coverage is ~0.03, and three splits can land in the tail).
"""
import itertools
import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from triage_common import DATA_PATH, EXT_METRICS_DIR, PROJECT_ROOT, load_raw_dataset, load_seed, transform_features
from run_conformal_triage import MaskedA4
from triage_core import ADA_CUTOFF, LABS, class_thresholds, mask_key, prediction_sets

NHANES_DIR = os.path.join(PROJECT_ROOT, "data", "nhanes")
CYCLES = "GHI"
FEATURES = ["family_history_diabetes", "age", "physical_activity_minutes_per_week", "bmi", "systolic_bp",
            "glucose_fasting", "glucose_postprandial", "hba1c"]
ETHNICITY = {1: "Mexican American", 2: "Other Hispanic", 3: "White", 4: "Black", 6: "Asian", 7: "Other"}
SCENARIOS = {"real": [], "drop_hba1c": ["hba1c"], "drop_fasting": ["glucose_fasting"],
             "drop_hba1c_fasting": ["hba1c", "glucose_fasting"], "drop_all_labs": LABS}
PA_DOMAINS = [("PAQ605", "PAQ610", "PAD615"), ("PAQ620", "PAQ625", "PAD630"), ("PAQ635", "PAQ640", "PAD645"),
              ("PAQ650", "PAQ655", "PAD660"), ("PAQ665", "PAQ670", "PAD675")]
MIN_N = 30
N_SPLITS = 50


CYCLE_YEAR = {"G": 2011, "H": 2013, "I": 2015}
URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}_{cycle}.xpt"


def read(name, cycle):
    """Reads one public NHANES file, downloading it from the CDC on first use (data/nhanes is git-ignored)."""
    path = os.path.join(NHANES_DIR, f"{name}_{cycle}.xpt")
    if not os.path.exists(path):
        os.makedirs(NHANES_DIR, exist_ok=True)
        urllib.request.urlretrieve(URL.format(year=CYCLE_YEAR[cycle], name=name, cycle=cycle), path)
    return pd.read_sas(path, format="xport").set_index("SEQN")


def activity_minutes(p):
    """Minutes per week over work, transport and recreation; NaN if any domain is unknown."""
    total = pd.Series(0.0, index=p.index)
    for q, days, mins in PA_DOMAINS:
        d = p[days].where(p[days].between(1, 7))
        m = p[mins].where(p[mins].between(1, 1440))
        part = np.where(p[q] == 2, 0.0, np.where(p[q] == 1, d * m, np.nan))
        total = total + part
    return total


def load_nhanes():
    frames = []
    for c in CYCLES:
        d = read("DEMO", c)[["RIDAGEYR", "RIAGENDR", "RIDRETH3", "RIDEXPRG", "RIDSTATR"]]
        d = d.join(read("GHB", c)["LBXGH"]).join(read("GLU", c)["LBXGLU"]).join(read("OGTT", c)["LBXGLT"])
        d = d.join(read("BMX", c)["BMXBMI"]).join(read("DIQ", c)["DIQ010"]).join(read("MCQ", c)["MCQ300C"])
        bp = read("BPX", c)[["BPXSY1", "BPXSY2", "BPXSY3"]]
        d = d.join(bp.mean(axis=1).rename("SBP")).join(activity_minutes(read("PAQ", c)).rename("PA"))
        d["cycle"] = c
        frames.append(d)
    d = pd.concat(frames)
    d = d[(d.RIDAGEYR >= 20) & (d.RIDSTATR == 2) & d.LBXGH.notna() & d.LBXGLU.notna() & (d.RIDEXPRG != 1)]
    out = pd.DataFrame({
        "family_history_diabetes": d.MCQ300C.map({1.0: 1, 2.0: 0}),
        "age": d.RIDAGEYR, "physical_activity_minutes_per_week": d.PA, "bmi": d.BMXBMI, "systolic_bp": d.SBP,
        "glucose_fasting": d.LBXGLU, "glucose_postprandial": d.LBXGLT, "hba1c": d.LBXGH,
        "gender": d.RIAGENDR.map({1.0: "Male", 2.0: "Female"}), "ethnicity": d.RIDRETH3.map(ETHNICITY),
        "diagnosed": (d.DIQ010 == 1).astype(int), "cycle": d.cycle,
    })
    out["y"] = ((d.DIQ010 == 1) | (d.LBXGH >= 6.5) | (d.LBXGLU >= 126)).astype(int).to_numpy()
    return out.reset_index()


def augment(X, rng, copies=5):
    """Same regimes as the Kaggle recipe (25% clean, 55% MCAR 5-30%, 20% one lab dropped), no noise."""
    parts = []
    lab_idx = [FEATURES.index(l) for l in LABS]
    for _ in range(copies):
        Z = X.copy()
        u = rng.random(len(Z))
        mcar = (u >= 0.25) & (u < 0.80)
        rate = rng.uniform(0.05, 0.30, len(Z))[:, None]
        Z[mcar[:, None] & (rng.random(Z.shape) < rate)] = np.nan
        tgt = np.where(u >= 0.80)[0]
        Z[tgt, np.array(lab_idx)[rng.integers(0, 3, len(tgt))]] = np.nan
        parts.append(Z)
    return np.vstack(parts)


def ada_rule(df):
    r = np.zeros(len(df), dtype=bool)
    for c, t in ADA_CUTOFF.items():
        r |= (df[c].to_numpy() >= t)  # NaN compares False: a missing lab cannot trigger the rule
    return r


def main():
    nh = load_nhanes()
    print(f"NHANES cohort n={len(nh)}, prevalence={nh.y.mean():.3f}, OGTT present={nh.glucose_postprandial.notna().mean():.3f}")
    kag = load_raw_dataset(DATA_PATH)
    s = load_seed(kag, 42)
    a4 = MaskedA4(s)
    assert a4.cols == FEATURES, a4.cols
    tr_k = s["splits"]["train"]
    lo = {c: tr_k[c].min() for c in FEATURES[1:]}
    hi = {c: tr_k[c].max() for c in FEATURES[1:]}
    kag_thr = {a: {mask_key(m): class_thresholds(a4.logits("val", m), s["y"]["val"], a)
                   for m in itertools.product((0, 1), repeat=len(FEATURES))} for a in (0.05, 0.10)}

    def a4_logits(df):
        d = df[FEATURES].copy()
        for c in FEATURES[1:]:
            d[c] = d[c].clip(lo[c], hi[c])
        x = transform_features(d, s["prep_cons"])
        keys = [mask_key(r) for r in np.hstack([x["m_cat"], x["m_num"]]).astype(int)]
        return a4.net.logits(x["x_num"], x["x_cat"][:, 0], x["m_num"]), keys

    disc, cov, grp = [], [], []
    for seed in range(N_SPLITS):
        tr, rest = train_test_split(nh, test_size=0.5, stratify=nh.y, random_state=seed)
        va, te = train_test_split(rest, test_size=0.5, stratify=rest.y, random_state=seed)
        rng = np.random.default_rng(seed)
        Xtr = tr[FEATURES].to_numpy(float)
        hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=True, random_state=seed)
        hgb.fit(augment(Xtr, rng), np.tile(tr.y.to_numpy(), 5))
        for sc, drop in SCENARIOS.items():
            dv, dt = va.copy(), te.copy()
            for c in drop:
                dv[c], dt[c] = np.nan, np.nan
            yv, yt = dv.y.to_numpy(), dt.y.to_numpy()
            ogtt_v, ogtt_t = va.glucose_postprandial.notna().to_numpy(), te.glucose_postprandial.notna().to_numpy()
            zt_a4, keys_t = a4_logits(dt)
            scores = {"A4_transfer": (a4_logits(dv)[0], zt_a4),
                      "HGB_aug": (hgb.decision_function(dv[FEATURES].to_numpy(float)),
                                  hgb.decision_function(dt[FEATURES].to_numpy(float)))}
            rule = ada_rule(dt)
            disc.append({"seed": seed, "scenario": sc, "model": "ADA_rule", "accuracy": (rule == yt).mean(),
                         "recall_1": rule[yt == 1].mean(), "recall_0": (~rule[yt == 0]).mean(), "roc_auc": np.nan})
            for name, (zv, zt) in scores.items():
                p = zt >= 0
                disc.append({"seed": seed, "scenario": sc, "model": name, "accuracy": (p == yt).mean(),
                             "recall_1": p[yt == 1].mean(), "recall_0": (~p[yt == 0]).mean(), "roc_auc": roc_auc_score(yt, zt)})
                # Imposed: OGTT masked for every Val patient (MCAR view of the OGTT-absent pattern).
                dv_imp = dv.copy()
                dv_imp["glucose_postprandial"] = np.nan
                zv_imp = a4_logits(dv_imp)[0] if name == "A4_transfer" else hgb.decision_function(dv_imp[FEATURES].to_numpy(float))
                for a in (0.05, 0.10):
                    t_marg = class_thresholds(zv, yv, a)
                    methods = {
                        "marginal": {True: t_marg, False: t_marg},
                        "imposed": {True: class_thresholds(zv[ogtt_v], yv[ogtt_v], a),
                                    False: class_thresholds(zv_imp, yv, a)},
                        "real": {True: class_thresholds(zv[ogtt_v], yv[ogtt_v], a),
                                 False: class_thresholds(zv[~ogtt_v], yv[~ogtt_v], a)},
                    }
                    if name == "A4_transfer":
                        methods["kaggle"] = None
                    for meth, t in methods.items():
                        if t is None:
                            tt = np.array([kag_thr[a][k] for k in keys_t])
                            sets = prediction_sets(zt, tt[:, 0], tt[:, 1])
                        else:
                            sets = np.zeros((len(zt), 2), dtype=bool)
                            for pat in (True, False):
                                sel = ogtt_t == pat
                                sets[sel] = prediction_sets(zt[sel], *t[pat])
                        for pat, sel in (("ogtt_present", ogtt_t), ("ogtt_absent", ~ogtt_t), ("all", np.ones_like(ogtt_t))):
                            y_s, s_s = yt[sel], sets[sel]
                            c = s_s[np.arange(len(y_s)), y_s]
                            single = s_s.sum(1) == 1
                            cov.append({"seed": seed, "scenario": sc, "model": name, "alpha": a, "method": meth,
                                        "ogtt": pat, "n": int(sel.sum()), "n_1": int(y_s.sum()),
                                        "coverage_0": c[y_s == 0].mean(), "coverage_1": c[y_s == 1].mean(),
                                        "decided_rate": single.mean(),
                                        "ppv": y_s[single & s_s[:, 1]].mean() if (single & s_s[:, 1]).any() else np.nan,
                                        "npv": 1 - y_s[single & s_s[:, 0]].mean() if (single & s_s[:, 0]).any() else np.nan})
                        if meth == "real":
                            for attr in ("gender", "ethnicity"):
                                for g in te[attr].unique():
                                    for lab in (0, 1):
                                        sel = (te[attr].to_numpy() == g) & (yt == lab)
                                        nv = int(((va[attr].to_numpy() == g) & (yv == lab)).sum())
                                        grp.append({"seed": seed, "scenario": sc, "model": name, "alpha": a,
                                                    "attribute": attr, "group": g, "label": lab, "n_val": nv,
                                                    "n_test": int(sel.sum()), "covered": int(sets[sel, lab].sum())})
        if seed % 10 == 9:
            print(f"[split {seed + 1}/{N_SPLITS}] done", flush=True)
    disc, cov, grp = pd.DataFrame(disc), pd.DataFrame(cov), pd.DataFrame(grp)
    grp["coverage"] = grp.covered / grp.n_test
    for d, n in ((disc, "nhanes_discrimination.csv"), (cov, "nhanes_coverage.csv"), (grp, "nhanes_subgroups.csv")):
        d.to_csv(os.path.join(EXT_METRICS_DIR, n), index=False)
    cohort = {"n": len(nh), "prevalence": nh.y.mean(), "diagnosed": nh.diagnosed.mean(),
              "ogtt_present": nh.glucose_postprandial.notna().mean(),
              "ogtt_present_y1": nh.glucose_postprandial.notna()[nh.y == 1].mean(),
              "ogtt_present_y0": nh.glucose_postprandial.notna()[nh.y == 0].mean(),
              **{f"missing_{c}": nh[c].isna().mean() for c in FEATURES},
              **{f"outside_kaggle_range_{c}": ((nh[c] < lo[c]) | (nh[c] > hi[c])).mean() for c in FEATURES[1:]}}
    pd.Series(cohort).to_csv(os.path.join(EXT_METRICS_DIR, "nhanes_cohort.csv"), header=["value"])
    print(pd.Series(cohort).round(3).to_string())
    q = lambda v: v.quantile(0.05)
    for d, keys, cols in ((disc, ["scenario", "model"], ["accuracy", "recall_1", "recall_0", "roc_auc"]),
                          (cov[cov.alpha == 0.10], ["scenario", "model", "method", "ogtt"], ["coverage_0", "coverage_1", "decided_rate"])):
        print(d.groupby(keys, sort=False)[cols].agg(["mean", q]).round(3).to_string())
    g = grp[grp.n_val >= MIN_N].groupby(["model", "scenario", "alpha", "attribute", "group", "label"], sort=False)
    gs = g.agg(n_test=("n_test", "mean"), coverage=("coverage", "mean"), p05=("coverage", q),
               p95=("coverage", lambda v: v.quantile(0.95))).reset_index()
    gs.to_csv(os.path.join(EXT_METRICS_DIR, "nhanes_subgroups_summary.csv"), index=False)
    print(gs[(gs.alpha == 0.10) & (gs.scenario.isin(["real", "drop_hba1c"]))].round(3).to_string())

if __name__ == "__main__":
    main()
