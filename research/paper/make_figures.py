"""Builds the paper's figures from the saved experiment CSVs."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, "..", "..", "diabetes-tabtransformer", "research_extensions", "outputs", "metrics")
OUT = os.path.join(HERE, "latex", "figures")
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#b5b5b5",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 220})


def pipeline():
    fig, ax = plt.subplots(figsize=(6.9, 2.75)); ax.axis("off"); ax.set_xlim(-1, 101); ax.set_ylim(0, 40)
    def box(x, y, w, h, t, c="#eef4fc", e=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=c, ec=e, lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8, linespacing=1.35)
    def arrow(a, b, rad=0.0, ls="-"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1, color=MUTED, ls=ls,
                                     connectionstyle=f"arc3,rad={rad}"))
    box(0, 22, 17, 14, "Patient record\n(some labs\nmissing)")
    box(22, 22, 19, 14, "Robust network\nvalues + missing\nflags → logit")
    box(46, 22, 23, 14, "Conformal set\nthresholds for this\nmissingness pattern")
    box(76, 31, 24, 8, "One label: decide", "#f1f1f1", MUTED)
    box(76, 19, 24, 8, "Two labels: defer", "#f1f1f1", MUTED)
    box(40, 3, 35, 9, "Recommend next test (highest\nexpected resolution rate)", "#fdf1ec", ORANGE)
    arrow((17, 29), (22, 29)); arrow((41, 29), (46, 29)); arrow((69, 31), (76, 35)); arrow((69, 27), (76, 23))
    ax.plot([88, 88, 75.8], [19, 7.5, 7.5], color=MUTED, lw=1); arrow((76.5, 7.5), (75, 7.5))
    ax.plot([40, 8.5, 8.5], [7.5, 7.5, 21], color=MUTED, lw=1); arrow((8.5, 20), (8.5, 22))
    ax.text(24, 8.7, "result added to record", ha="center", fontsize=7.5, color=MUTED)
    fig.savefig(os.path.join(OUT, "fig1_pipeline.png"), bbox_inches="tight", facecolor="white"); plt.close(fig)


def controls():
    c = pd.read_csv(os.path.join(M, "controls_summary.csv"))
    a0 = pd.read_csv(os.path.join(M, "multiseed_a0_vs_a4_summary.csv")).query("model=='A0_Baseline_Uncal'").set_index("scenario")["accuracy"]
    rows = [("clean", "No corruption"), ("mcar_10", "10% missing at random"), ("mcar_20", "20% missing at random"),
            ("mcar_30", "30% missing at random"), ("drop_hba1c", "HbA1c missing"),
            ("drop_glucose_and_hba1c", "HbA1c + fasting\nglucose missing"), ("noise_0.25", "Noise, 0.25 SD"),
            ("mcar_20_noise_0.25", "20% missing + noise")]
    series = [("A0 TabTransformer, clean training", None, ORANGE, "o", -.24), ("Gradient boosting, clean training", "HGB_clean", ORANGE, "D", -.12),
              ("A4 robust TabTransformer", "A4", BLUE, "o", 0.0), ("MLP without Transformer, augmented", "MLP_aug", BLUE, "s", .12),
              ("Gradient boosting, augmented", "HGB_aug", BLUE, "D", .24)]
    fig, ax = plt.subplots(figsize=(6.7, 4.2))
    for lab, key, col, mk, dy in series:
        xs = [100 * (a0[s] if key is None else c[(c.model == key) & (c.scenario == s)].accuracy_mean.iloc[0]) for s, _ in rows]
        ax.scatter(xs, [i + dy for i in range(len(rows))], s=26, marker=mk, color=col, edgecolor="white", lw=.6, label=lab, zorder=3)
    for i in range(len(rows)):
        if i: ax.axhline(i - .5, color=GRID, lw=.7)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows]); ax.invert_yaxis(); ax.set_xlim(58, 94)
    ax.set_xlabel("Test accuracy (%), mean of three seeds"); ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(.5, -.11))
    fig.savefig(os.path.join(OUT, "fig2_controls.png"), bbox_inches="tight", facecolor="white"); plt.close(fig)


def coverage():
    d = pd.read_csv(os.path.join(M, "conformal_lab_patterns.csv")).query("alpha==0.05 and model=='A4'")
    d = d.groupby(["missing", "method"], sort=False)[["coverage_0", "coverage_1"]].mean() * 100
    names = {"none": "None", "glucose_fasting": "Fasting", "glucose_postprandial": "Postprandial", "glucose_fasting+glucose_postprandial": "Fasting + postprandial",
             "hba1c": "HbA1c", "hba1c+glucose_fasting": "HbA1c + fasting", "hba1c+glucose_postprandial": "HbA1c + postprandial",
             "hba1c+glucose_fasting+glucose_postprandial": "All three"}
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.1), sharey=True)
    for ax, col, t in zip(axes, ("coverage_0", "coverage_1"), ("Patients without diabetes", "Patients with diabetes")):
        for i, k in enumerate(names):
            a, b = d.loc[(k, "clean_calibrated"), col], d.loc[(k, "pattern_calibrated"), col]
            ax.plot([a, b], [i, i], color="#c9c9c9", lw=1.5, zorder=1)
            ax.scatter(a, i, s=34, color=ORANGE, marker="D", edgecolor="white", lw=.6, zorder=2, label="Calibrated on complete records" if not i else None)
            ax.scatter(b, i, s=38, color=BLUE, edgecolor="white", lw=.6, zorder=3, label="Calibrated per missingness pattern" if not i else None)
        ax.axvline(95, color=INK, lw=.8, ls=(0, (4, 3)), zorder=0); ax.set_xlim(-4, 104); ax.set_title(t, fontsize=9, loc="left")
        ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0); ax.set_xlabel("Coverage (%)")
    axes[0].text(93, 7.45, "95% target", ha="right", va="center", fontsize=7.5, color=MUTED)
    axes[0].set_yticks(range(len(names)), names.values()); axes[0].set_ylim(7.8, -.6); axes[0].set_ylabel("Missing glycaemic tests")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(.55, -.08))
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_coverage.png"), bbox_inches="tight", facecolor="white"); plt.close(fig)


def sequential():
    d = pd.read_csv(os.path.join(M, "conformal_sequential.csv")).query("start=='no_labs'").groupby(["alpha", "method"]).mean(numeric_only=True)
    names = {"naive": "Uncorrected", "tuned": "Tuned on validation", "union_bound": "Union bound", "order_everything": "Order all tests"}
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.7), sharey=True, sharex=True)
    for ax, a in zip(axes, (0.10, 0.05)):
        for m, lab in names.items():
            x, y = d.loc[(a, m), "mean_tests_ordered"], 100 * d.loc[(a, m), "coverage"]
            ax.scatter(x, y, s=42, color=ORANGE if m == "naive" else (MUTED if m == "order_everything" else BLUE), zorder=3, edgecolor="white", lw=.6)
            right = m == "order_everything"
            ax.annotate(lab, (x, y), xytext=(0 if right else 7, -13 if right else -2.5), textcoords="offset points", ha="right" if right else "left", fontsize=8)
        ax.axhline(100 * (1 - a), color=INK, lw=.8, ls=(0, (4, 3)), zorder=0); ax.set_title(f"Target coverage {100*(1-a):.0f}%", fontsize=9, loc="left")
        ax.set_xlim(.4, 3.25); ax.set_ylim(80, 100); ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0); ax.set_xlabel("Mean tests ordered per patient (max 3)")
    axes[0].set_ylabel("Coverage of final answer (%)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_sequential.png"), bbox_inches="tight", facecolor="white"); plt.close(fig)


def intervals():
    c = pd.read_csv(os.path.join(M, "decision_interval_cutoffs_seed42.csv"))
    d = pd.read_csv(os.path.join(M, "decision_intervals.csv")).query("alpha==0.10").groupby("state", sort=False).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.5), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    for ax, (state, lab, ada, unit, bins) in zip(axes[:2], (("fasting_only", "HbA1c", 6.5, "%", [6.3 + 0.05 * i for i in range(9)]),
                                                         ("hba1c_only", "Fasting glucose", 126, "mg/dL", range(116, 138, 2)))):
        v = c.query("state==@state").high_cut.dropna()
        ax.hist(v, bins=bins, color=BLUE, edgecolor="white", lw=.6)
        ax.axvline(ada, color=INK, lw=.8, ls=(0, (4, 3)))
        ax.text(ada, ax.get_ylim()[1] * .97, f"ADA {ada:g} ", fontsize=7.5, color=MUTED, va="top", ha="right")
        ax.set_title(f"{lab}: learned cut-off", fontsize=9, loc="left"); ax.set_xlabel(f"Lowest value for 'diabetes likely' ({unit})")
        ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.tick_params(length=0)
    ax = axes[2]
    names = {"no_labs": "No labs → HbA1c", "fasting_only": "Fasting → HbA1c", "hba1c_only": "HbA1c → fasting", "hba1c_fasting": "Both → postprandial"}
    for i, k in enumerate(names):
        lo, gap, hi = (100 * d.loc[k, x] for x in ("land_low", "land_gap", "land_high"))
        ax.barh(i, lo, color=ORANGE, height=.62, label="Low risk" if not i else None)
        ax.barh(i, gap, left=lo, color="#d9d9d9", height=.62, label="Still undecided" if not i else None)
        ax.barh(i, hi, left=lo + gap, color=BLUE, height=.62, label="Diabetes likely" if not i else None)
    ax.set_yticks(range(4), names.values()); ax.set_ylim(3.5, -.5); ax.set_xlim(0, 100); ax.tick_params(length=0)
    ax.set_xlabel("Deferred patients (%)"); ax.set_title("Where the true result falls", fontsize=9, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(.42, -.3), ncol=3, frameon=False, fontsize=7.5, handlelength=1, columnspacing=1)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig6_intervals.png"), bbox_inches="tight", facecolor="white"); plt.close(fig)


def informative():
    d = pd.read_csv(os.path.join(M, "informative_missingness.csv")).query("alpha==0.10 and mode=='entry_only'")
    d = d.groupby(["entry", "method"], sort=False)[["coverage_0", "coverage_1", "share_of_patients"]].mean()
    names = {"none": "No labs", "glucose_fasting": "Fasting only", "hba1c": "HbA1c only", "hba1c+glucose_fasting": "HbA1c + fasting",
             "glucose_fasting+glucose_postprandial": "Fasting + postprandial", "hba1c+glucose_fasting+glucose_postprandial": "All three"}
    style = {"imposed": (ORANGE, "D", "Pattern imposed on everyone"), "weighted": (BLUE, "o", "Weighted by ordering propensity"),
             "oracle": ("white", "o", "Oracle: labelled patients in pattern")}
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9), sharey=True)
    for ax, col, t in zip(axes, ("coverage_0", "coverage_1"), ("Patients without diabetes", "Patients with diabetes")):
        for i, k in enumerate(names):
            vals = [100 * d.loc[(k, m), col] for m in style]
            ax.plot([min(vals), max(vals)], [i, i], color="#c9c9c9", lw=1.5, zorder=1)
            for m, v in zip(style, vals):
                c, mk, lab = style[m]
                ax.scatter(v, i, s=36, color=c, marker=mk, edgecolor=INK if m == "oracle" else "white", lw=.7,
                           zorder=3 if m == "weighted" else 2, label=lab if not i else None)
        ax.axvline(90, color=INK, lw=.8, ls=(0, (4, 3)), zorder=0); ax.set_xlim(70, 100); ax.set_title(t, fontsize=9, loc="left")
        ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0); ax.set_xlabel("Coverage (%)")
    axes[0].set_yticks(range(len(names)), [f"{v} ({100 * d.loc[(k, 'imposed'), 'share_of_patients']:.0f}%)" for k, v in names.items()])
    axes[0].set_ylim(len(names) - .4, -.6); axes[0].set_ylabel("Labs at arrival (share)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(.55, -.09))
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig7_informative.png"), bbox_inches="tight", facecolor="white"); plt.close(fig)


def _flow(ax, x, y, w, h, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc="white", ec=color, lw=1.1))
    ax.add_patch(FancyBboxPatch((x, y + h - 5), w, 5, boxstyle="round,pad=0,rounding_size=1", fc=color, ec=color, lw=1.1))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=7.6, color="white", weight="bold")
    ax.text(x + 1.2, y + (h - 5) / 2, "\n".join(lines), ha="left", va="center", fontsize=6.6, linespacing=1.5)


def _arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1.1, color=MUTED, shrinkA=0, shrinkB=0))


def framework():
    """High-level view of the whole study (Introduction)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.1)); ax.axis("off"); ax.set_xlim(-1, 101); ax.set_ylim(-1, 57)
    w, xs = 22.5, (0, 25.8, 51.6, 77.4)
    top = (("1  Data", ["Kaggle: 100,000 records", "Leaking columns dropped", "3 seeds, 70/15/15 splits", "NHANES 2011–2016:", "7,413 adults (external)"]),
           ("2  Robust training", ["Consensus features", "Missing-value flags", "Simulated missing tests", "and measurement noise", "Controls: MLP, boosting,", "TabPFN"]),
           ("3  Calibration", ["Conformal thresholds per", "class and missing pattern", "Error budget split over", "sequential tests", "Weights for informative", "test ordering"]),
           ("4  Triage output", ["Decide: diabetes likely", "or low-risk signal", "Defer: recommend next", "test, with the values", "that would decide"]))
    for x, (t, ls) in zip(xs, top):
        _flow(ax, x, 29, w, 27, t, ls, BLUE)
    for x in xs[:3]:
        _arrow(ax, (x + w + .3, 42), (x + 25.5, 42))
    _flow(ax, 0, 0, 48.3, 19, "5  Evaluation", ["Accuracy and ROC-AUC under missing tests and noise", "Coverage, decided share and tests ordered per patient",
                                                 "Transfer to NHANES; coverage by sex and ethnicity"], ORANGE)
    _flow(ax, 51.6, 0, 48.3, 19, "6  Reproducible deployment", ["PHP API checked against the research code; Angular UI", "GitHub Actions: backend, frontend and end-to-end",
                                                                "Docker Compose, AWS EC2 script, Ansible monitoring"], ORANGE)
    ax.plot([88.6, 88.6], [29, 24], color=MUTED, lw=1.1); ax.plot([24, 88.6], [24, 24], color=MUTED, lw=1.1)
    _arrow(ax, (24, 24), (24, 19.4)); _arrow(ax, (75.7, 24), (75.7, 19.4))
    fig.savefig(os.path.join(OUT, "fig0_framework.png"), bbox_inches="tight", facecolor="white", dpi=300); plt.close(fig)


def delivery():
    """Continuous integration and delivery pipeline (deployment section)."""
    fig, ax = plt.subplots(figsize=(7.2, 2.75)); ax.axis("off"); ax.set_xlim(-1, 101); ax.set_ylim(-1, 38)
    _flow(ax, 0, 9, 17, 19, "Git push", ["Feature branch", "Pull request", "to main"], BLUE)
    for y, t, l in ((26.5, "Backend CI", "PHPUnit, Python parity"), (13.2, "Frontend CI", "Vitest, production build"),
                    (0, "Integration and E2E", "API, CORS, browser, Ansible")):
        _flow(ax, 23, y, 28, 11, t, [l], BLUE)
        _arrow(ax, (17.3, 18.5), (22.8, y + 5.5)); _arrow(ax, (51.3, y + 5.5), (56.8, 18.5))
    _flow(ax, 57, 9, 18.5, 19, "Docker Compose", ["PHP + Apache API", "nginx + Angular", "Health-gated start"], BLUE)
    _flow(ax, 81.5, 21, 18.5, 16, "AWS EC2", ["Ubuntu, port 80", "setup.sh"], ORANGE)
    _flow(ax, 81.5, 0, 18.5, 16, "Ansible", ["node_exporter", "Idempotent"], ORANGE)
    _arrow(ax, (75.8, 19), (81.3, 28)); _arrow(ax, (75.8, 18), (81.3, 9))
    fig.savefig(os.path.join(OUT, "fig8_delivery.png"), bbox_inches="tight", facecolor="white", dpi=300); plt.close(fig)


if __name__ == "__main__":
    framework(); delivery(); pipeline(); controls(); coverage(); sequential(); intervals(); informative()
