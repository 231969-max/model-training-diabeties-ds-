"""Tests for the research triage core. The PHP port is tested against it in backend/tests.

Run: python -m pytest test_triage.py
"""
import numpy as np

from triage_core import TriageEngine, class_thresholds, conformal_quantile, prediction_sets

engine = TriageEngine("backend/models/triage_artifact.json")

FULL = {"family_history_diabetes": 0, "age": 45, "physical_activity_minutes_per_week": 120, "bmi": 25,
        "systolic_bp": 118, "glucose_fasting": 95, "glucose_postprandial": 120, "hba1c": 5.4}


def test_quantile_uses_finite_sample_correction():
    assert conformal_quantile(np.arange(1, 10.0), 0.1) == 9  # ceil(10 * 0.9) = 9th of 9
    assert conformal_quantile(np.arange(1, 9.0), 0.1) == float("inf")


def test_label_conditional_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 40000)
    z = rng.normal(2 * y - 1, 1.5)
    t = class_thresholds(z[:20000], y[:20000], 0.1)
    sets, yt = prediction_sets(z[20000:], *t), y[20000:]
    for c in (0, 1):
        assert abs(sets[yt == c, c].mean() - 0.9) < 0.015


def test_complete_records_are_decided():
    assert engine.triage({**FULL, "age": 22, "hba1c": 4.6})["decision"] == "low_risk"
    sick = engine.triage({**FULL, "hba1c": 8.5, "glucose_fasting": 160, "glucose_postprandial": 230})
    assert sick["decision"] == "high_risk" and sick["next_best_test"] is None


def test_complete_but_ambiguous_record_defers_without_recommending_a_test():
    """16% of patients below every ADA cutoff are labelled diabetic, so normal labs alone often cannot decide."""
    r = engine.triage(FULL)
    assert r["decision"] == "defer" and r["next_best_test"] is None


def test_missing_labs_defer_and_recommend_a_missing_lab():
    r = engine.triage({"age": 52, "bmi": 29, "glucose_fasting": 110})
    assert r["decision"] == "defer"
    assert r["next_best_test"]["test"] == "hba1c"
    assert set(r["next_best_test"]["alternatives"]) == {"hba1c", "glucose_postprandial"}


def test_every_missingness_pattern_has_thresholds():
    n = 2 ** len(engine.feature_order)
    assert all(len(t) == n for t in engine.thresholds.values())


def test_smaller_alpha_never_shrinks_the_set():
    for hb in np.linspace(5, 8, 13):
        rec = {**FULL, "hba1c": float(hb)}
        assert set(engine.triage(rec, 0.10)["prediction_set"]) <= set(engine.triage(rec, 0.05)["prediction_set"])


def test_decision_intervals_agree_with_resubmitting_the_record():
    """Each interval must say what the engine actually decides once that lab value is entered."""
    rec = {k: v for k, v in FULL.items() if k not in ("hba1c", "glucose_postprandial")}
    rec["glucose_fasting"] = 112
    nxt = engine.triage(rec)["next_best_test"]
    assert nxt["test"] == "hba1c"
    ivs = nxt["decision_intervals"]
    lo, hi = engine.ranges["hba1c"]
    assert ivs[0]["from"] >= lo - 1e-9 and ivs[-1]["to"] <= hi + 1e-9
    assert all(a["to"] < b["from"] for a, b in zip(ivs, ivs[1:]))
    for iv in ivs:
        for v in {iv["from"], iv["to"], round((iv["from"] + iv["to"]) / 2 / 0.05) * 0.05}:
            if iv["from"] <= v <= iv["to"]:
                assert engine.triage({**rec, "hba1c": v})["decision"] == iv["decision"], (v, iv)


def test_hba1c_intervals_put_the_high_risk_cutoff_near_the_ada_threshold():
    rec = {k: v for k, v in FULL.items() if k not in ("hba1c", "glucose_postprandial")}
    ivs = engine.triage({**rec, "glucose_fasting": 112})["next_best_test"]["decision_intervals"]
    high = [iv["from"] for iv in ivs if iv["decision"] == "high_risk"]
    assert high and 6.0 <= min(high) <= 7.0
