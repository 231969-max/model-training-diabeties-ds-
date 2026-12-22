"""Writes the paper as LaTeX (latex/main.tex, Elsevier elsarticle). Result numbers are read from the experiment CSVs.

Edit the text here, not in main.tex, which is overwritten. References are in latex/references.bib.
"""
import json
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, "..", "..", "diabetes-tabtransformer", "research_extensions", "outputs", "metrics")


def rd(name):
    return pd.read_csv(os.path.join(M, name))


C = rd("controls_summary.csv").set_index(["scenario", "model"])
SCEN = list(dict.fromkeys(C.index.get_level_values(0)))
ms = rd("multiseed_a0_vs_a4_summary.csv")
A0 = ms[ms.model == "A0_Baseline_Uncal"].set_index("scenario")
L = rd("conformal_lab_patterns.csv").groupby(["alpha", "model", "missing", "method"]).mean(numeric_only=True)
Q = rd("conformal_sequential.csv").groupby(["alpha", "start", "method"]).mean(numeric_only=True)
R = rd("conformal_mcar.csv").groupby(["alpha", "rate", "method"]).mean(numeric_only=True)
O = rd("conformal_test_ordering.csv").groupby(["alpha", "start", "policy"]).mean(numeric_only=True)
RR = rd("conformal_resolution_rates.csv").groupby(["alpha", "have", "order"]).resolution_rate.mean()
with open(os.path.join(M, "controls_facts_mcnemar.json")) as f:
    facts = json.load(f)
DI = rd("decision_intervals.csv").groupby(["alpha", "state"]).mean(numeric_only=True)
IM = rd("informative_missingness.csv")
IMg = IM.groupby(["alpha", "mode", "entry", "method"]).mean(numeric_only=True)
SGT = rd("subgroup_coverage_tests.csv")
SG = rd("subgroup_coverage.csv")
TP = rd("tabpfn_control.csv")
TPm = TP.groupby(["scenario", "model"]).mean(numeric_only=True)
ND = rd("nhanes_discrimination.csv").groupby(["scenario", "model"]).mean(numeric_only=True)
NC = rd("nhanes_coverage.csv").groupby(["scenario", "model", "alpha", "method", "ogtt"]).mean(numeric_only=True)
NG = rd("nhanes_subgroups_summary.csv")
NCO = rd("nhanes_cohort.csv").set_index(rd("nhanes_cohort.csv").columns[0])["value"]
N_SPLITS = rd("nhanes_coverage.csv").seed.nunique()


def worst_cells(df, keys):
    """Lowest class-wise coverage over entry patterns with >= 50 patients of each class (mean over seeds)."""
    ok = df[(df.n_1 >= 50) & (df.n - df.n_1 >= 50)]
    return ok.groupby(keys + ["seed"])[["coverage_0", "coverage_1"]].min().min(axis=1).groupby(keys).mean()


IMW = worst_cells(IM, ["alpha", "mode", "method"])
# Kaggle subgroup audit: one-sided binomial tests of under-coverage, Benjamini-Hochberg.
_p = SGT.p_under.sort_values().to_numpy()
_bh = _p <= 0.05 * (pd.Series(range(1, len(_p) + 1)).to_numpy()) / len(_p)
SG_CELLS, SG_NOM, SG_BH = len(_p), int((_p < 0.05).sum()), int(_bh.nonzero()[0].max() + 1) if _bh.any() else 0
SGg = SG[(SG.method == "pattern") & (SG.alpha == 0.10)].groupby(["attribute", "group", "label"]).coverage.mean()


def nworst(sc, model, method, alpha=0.10):
    """Lowest class-wise NHANES coverage over the two real OGTT patterns."""
    return min(NC.loc[(sc, model, alpha, method, o), c] for o in ("ogtt_present", "ogtt_absent") for c in ("coverage_0", "coverage_1"))


def pc(v, d=1):
    return f"{100 * v:.{d}f}%"


def acc(sc, m):
    return pc(C.loc[(sc, m), "accuracy_mean"], 2)


gap_mlp = max(abs(C.loc[(s, "A4"), "accuracy_mean"] - C.loc[(s, "MLP_aug"), "accuracy_mean"]) for s in SCEN)
gap_auc = max(abs(C.loc[(s, "A4"), "roc_auc_mean"] - C.loc[(s, "MLP_aug"), "roc_auc_mean"]) for s in SCEN)
mcn = [v["MLP_aug"]["p_value"] for v in facts["mcnemar_vs_A4"].values()]
n_sig, n_bonf = sum(p < 0.05 for p in mcn), sum(p < 0.05 / len(mcn) for p in mcn)
enc = facts["encoder_tabulation"]["seed_42"]
maxgap = max(v["max_abs_logit_gap_table_vs_transformer"] for v in facts["encoder_tabulation"].values())
assert maxgap < 1e-5 and n_bonf == 1
print(f"MLP vs A4: max acc gap {gap_mlp:.4f}, max AUC gap {gap_auc:.4f}, p<.05 {n_sig}/{len(mcn)}, Bonferroni {n_bonf}")


# ------------------------------------------------------------------ LaTeX output
OUT = []
CITE = ["sun2022idf", "khaidar2025", "huang2020tabtransformer", "mukherjee2026xai", "natarajan2025adaptive", "chen2026consensus",
        "rossi2026dream", "khan2026comparative", "grinsztajn2022trees", "lemorvan2021imputation", "guo2017calibration",
        "vovk2005algorithmic", "angelopoulos2023conformal", "zaffran2023missing", "aronsson2025afa", "hoarau2025reducing",
        "bernardino2026sampling", "ada2025diagnosis", "hollmann2025tabpfn", "zaffran2024predictive", "fan2025mask", "kong2025fair",
        "tibshirani2019covariate", "wachter2018counterfactual", "kanamori2023recourse", "romano2020equalized",
        "matabuena2024screening", "mujahid2026beyond", "nhanes", "menke2015prevalence", "tiwari2025multiclass",
        "netayawijit2025smote", "dellacorte2025deployable", "syahla2025klasifikasi", "boettiger2015docker",
        "kreuzberger2023mlops"]
SYMBOLS = {"≥": r"$\geq$", "≤": r"$\leq$", "α": r"$\alpha$", "×": r"$\times$", "→": r"$\rightarrow$", "–": "--", "—": "---",
           "’": "'", "‘": "`", "“": "``", "”": "''", "é": r"\'e", "−": "$-$"}


def cite(m):
    r"""[2] or [20]–[22] or [7], [8] -> one \cite command."""
    nums = []
    for part in m.group(0).split(","):
        ends = [int(x) for x in re.findall(r"\d+", part)]
        nums += range(ends[0], ends[-1] + 1)
    return "\\cite{" + ",".join(CITE[n - 1] for n in nums) + "}"


def tex(text):
    """Inline markup: *italic*, **bold**, $math$ (copied), [[placeholder]], [n] citations, Section/Figure/Table references."""
    out = []
    for i, seg in enumerate(re.split(r"\$(.+?)\$", str(text))):
        if i % 2:
            out.append(f"${seg}$")
            continue
        for a in "%&#_":
            seg = seg.replace(a, "\\" + a)
        seg = re.sub(r"\[\[(.+?)\]\]", r"\\placeholder{\1}", seg)
        seg = re.sub(r"\[\d+\](?:(?:–|, )\[\d+\])*", cite, seg)
        seg = re.sub(r"\b(Section|Figure|Table) \{(\w[\w.-]*)\}",
                     lambda m: f"{m[1]}~\\ref{{{dict(Section='sec', Figure='fig', Table='tab')[m[1]]}:{m[2]}}}", seg)
        seg = re.sub(r"https://\S+?(?=[.,)]?(?:\s|$))", lambda m: "\\url{" + m[0].replace("\\_", "_") + "}", seg)
        for a, b in SYMBOLS.items():
            seg = seg.replace(a, b)
        out.append(seg)
    s = "".join(out)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"\*(.+?)\*", r"\\emph{\1}", s)
    assert s.isascii(), [c for c in s if not c.isascii()]
    return s


def P(text, indent=True):
    OUT.append(("" if indent else "\\noindent ") + tex(text) + "\n")


def H1(t, label):
    OUT.append(f"\\section{{{tex(t)}}}\\label{{sec:{label}}}\n")


def H2(t, label):
    OUT.append(f"\\subsection{{{tex(t)}}}\\label{{sec:{label}}}\n")


def EQ(body):
    OUT.append("\\begin{equation}\n" + body + "\n\\end{equation}\n")


def LIST(env, items):
    OUT.append(f"\\begin{{{env}}}\n" + "\n".join("  \\item " + tex(t) for t in items) + f"\n\\end{{{env}}}\n")


def FIG(name, label, caption, width=1.0):
    OUT.append(f"\\begin{{figure}}[!htbp]\n  \\centering\n  \\includegraphics[width={width:.2f}\\linewidth]{{figures/{name}}}\n"
               f"  \\caption{{{tex(caption.rstrip(".") + ".")}}}\\label{{fig:{label}}}\n\\end{{figure}}\n")


def TABLE(label, caption, header, rows, widths, note="", left_cols=(0,), size="\\small"):
    cols = "".join(f">{{\\{'raggedright' if j in left_cols else 'centering'}\\arraybackslash}}"
                   f"p{{\\dimexpr{w / sum(widths):.4f}\\linewidth-2\\tabcolsep\\relax}}" for j, w in enumerate(widths))
    line = lambda cells: " & ".join(cells) + " \\\\"
    OUT.append("\n".join([
        "\\begin{table}[!htbp]", "  \\centering", f"  \\caption{{{tex(caption.rstrip(".") + ".")}}}\\label{{tab:{label}}}", f"  {size}",
        "  \\setlength{\\tabcolsep}{3pt}", f"  \\begin{{tabular}}{{{cols}}}", "  \\toprule",
        "  " + line(f"\\textbf{{{tex(h)}}}" for h in header), "  \\midrule",
        *("  " + line(tex(c) for c in r) for r in rows), "  \\bottomrule", "  \\end{tabular}",
        *([f"  \\par\\smallskip\\parbox{{\\linewidth}}{{\\footnotesize {tex(note)}}}"] if note else []), "\\end{table}", ""]))


def words(text):
    """Words of running text: markup, citations and symbols do not count."""
    return len(re.findall(r"[A-Za-z0-9][\w.,%’'/-]*", re.sub(r"\[\d+\]|\$.+?\$", " ", text)))

# ------------------------------------------------------------------ values used in several places
u10, u05 = Q.loc[(0.10, "no_labs", "union_bound")], Q.loc[(0.05, "no_labs", "union_bound")]
n10, n05 = Q.loc[(0.10, "no_labs", "naive")], Q.loc[(0.05, "no_labs", "naive")]
t10 = Q.loc[(0.10, "no_labs", "tuned")]
CC, PCAL = "clean_calibrated", "pattern_calibrated"
hb = L.loc[(0.05, "A4", "hba1c")]
all3 = L.loc[(0.05, "A4", "hba1c+glucose_fasting+glucose_postprandial")]
pcal = L.xs((0.05, "A4", PCAL), level=("alpha", "model", "method"))[["coverage_0", "coverage_1"]].to_numpy()
di_f, di_h, di_n, di_b = (DI.loc[(0.10, k)] for k in ("fasting_only", "hba1c_only", "no_labs", "hba1c_fasting"))
im_f = {m: IMg.loc[(0.10, "entry_only", "glucose_fasting", m)] for m in ("imposed", "weighted", "oracle")}
im_a = {m: IMg.loc[(0.10, "entry_only", "hba1c+glucose_fasting+glucose_postprandial", m)] for m in ("imposed", "weighted", "oracle")}
im_s = {m: IMg.loc[(0.10, "sequential", "glucose_fasting", m)] for m in ("imposed", "weighted", "oracle")}
nh_marg = NC.loc[("real", "HGB_aug", 0.10, "marginal", "ogtt_absent")]
nh_real = NC.loc[("real", "HGB_aug", 0.10, "real", "ogtt_absent")]
_ng = NG[(NG.alpha == 0.10) & (NG.scenario == "real") & (NG.model == "HGB_aug")].coverage
ng_min, ng_max = _ng.min(), _ng.max()


# ------------------------------------------------------------------ front matter
TITLE = ("Diabetes Prediction from Incomplete Laboratory Records: Missingness-Conditional Conformal Triage "
         "with a Robust TabTransformer")
ABSTRACT = (
    "Models for diabetes prediction are normally evaluated on complete records, but laboratory tests are often missing in "
    f"practice. A conventionally trained TabTransformer falls from {pc(A0.loc['clean', 'accuracy'])} accuracy to "
    f"{pc(A0.loc['drop_hba1c', 'accuracy'])} when HbA1c is absent. We propose missingness-conditional conformal triage: a "
    "TabTransformer trained with simulated missingness, whose decision thresholds are calibrated for each pattern of missing "
    "inputs, and which either decides or recommends the next test. Previous diabetes studies report accuracy, explanations or "
    "calibration on complete records. Conformal methods for missing values were tested on general benchmarks with one prediction "
    "per record. Neither addresses which test to order next. Experiments use 100,000 public records and "
    f"{NCO['n']:,.0f} adults from NHANES 2011–2016. The main results are: "
    f"(1) without HbA1c, the proposed training raises accuracy to {pc(C.loc[('drop_hba1c', 'A4'), 'accuracy_mean'])}; "
    "(2) matched controls show that this gain comes from the training procedure, not from attention; "
    f"(3) at a 90% target, triage covers {pc(u10.coverage)} of patients with {u10.mean_tests_ordered:.2f} tests instead of three; "
    f"(4) the learned cut-offs, HbA1c {di_f.high_cut_median:.2f}% and fasting glucose {di_h.high_cut_median:.0f} mg/dL, match "
    "the diagnostic thresholds; "
    f"(5) when clinicians choose the tests, weighting raises coverage of diabetic patients with only fasting glucose from "
    f"{pc(im_f['imposed'].coverage_1)} to {pc(im_f['weighted'].coverage_1)}; "
    f"(6) on NHANES the model reaches ROC-AUC {ND.loc[('real', 'A4_transfer'), 'roc_auc']:.3f} without retraining. "
    f"High-risk decisions are reliable ({pc(u10.ppv)} correct); low-risk decisions are not ({pc(u10.npv)}). The system is "
    "released as tested containers with an automated delivery pipeline.")
KEYWORDS = ["Diabetes mellitus", "TabTransformer", "Missing data", "Conformal prediction", "Test ordering", "NHANES",
            "Reproducible research"]
OUT.append(r"""% Generated by research/paper/build_latex.py. Edit the text there, or stop running it once you edit this file by hand.
\documentclass[final,3p,times]{elsarticle}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,array,booktabs,graphicx,xcolor}
\usepackage[hidelinks]{hyperref}
\newcommand{\placeholder}[1]{\textcolor{red}{[#1]}}
\journal{Computer Methods and Programs in Biomedicine}
\emergencystretch=2em

\begin{document}
\begin{frontmatter}
\title{""" + tex(TITLE) + r"""}
\author{Areej Anwaar\fnref{id}}
\fntext[id]{Student ID: 231969.}
\affiliation{organization={Department of Creative Technologies, Air University}, city={Islamabad}, country={Pakistan}}

\begin{abstract}
""" + tex(ABSTRACT) + r"""
\end{abstract}

\begin{keyword}
""" + r" \sep ".join(KEYWORDS) + r"""
\end{keyword}
\end{frontmatter}
""")

# ------------------------------------------------------------------ 1
SECTION_START = len(OUT)
H1("Introduction", "introduction")
H2("Research problem", "problem")
P("Diabetes mellitus affected an estimated 537 million adults in 2021, and prevalence is projected to rise [1]. Machine learning "
  "models trained on routine clinical variables are widely proposed for earlier detection. Al Khaidar and Kurnia [2] applied "
  "TabTransformer [3], an architecture that uses self-attention over categorical features, to 100,000 patient profiles and "
  "reported 82.55% accuracy and a ROC-AUC of 0.9009. Such results assume that every input is available when the model is used.")
P("In screening clinics this is often not so. HbA1c may not have been ordered, a patient may not have fasted, and a glucose "
  "tolerance test takes two hours. These are also the inputs that matter most, because diabetes is defined by them [18]. A common "
  "remedy is to fill the gap with the median and to apply the model as if nothing had happened. On the dataset of [2] this "
  f"reduces the accuracy of the baseline from {pc(A0.loc['clean', 'accuracy'])} to {pc(A0.loc['drop_hba1c', 'accuracy'])} when "
  "HbA1c is absent. The cause is simple: the median HbA1c in these data is 6.52%, just above the diagnostic cutoff of 6.5%, so "
  "the imputed value is itself a positive test and nearly every patient is labelled diabetic. A model used in this setting has "
  "to answer two questions that accuracy on complete records does not address. Can its output still be trusted when a test is missing? And if "
  "not, which test should be ordered next?")
H2("Research gap", "gap")
P("Earlier work covers parts of these questions, but not their combination. Diabetes studies improve feature selection [5], [6], "
  "add explanations [4] or calibrate probabilities [7], [8], and evaluate on complete or imputed records. They do not say how far "
  "a prediction can be trusted once a particular test is missing. Conformal prediction gives guarantees for exactly that purpose "
  "and has been extended to missing values [14], [20], [21], but on general benchmarks and with one prediction per record. It "
  "therefore leaves open what happens when a system orders a test, looks again and stops as soon as the answer seems clear. "
  "Research on active feature acquisition does choose the next measurement [15], but does not ask what this does to a stated "
  "error rate. Finally, clinicians order tests for a reason, so the pattern of missing tests itself carries information, and "
  "methods that assume otherwise can fail in practice.")
P("In short, three things are missing: a check of diabetes models on records that lack the decisive tests, an error rate that "
  "remains valid when tests are ordered one after another, and an evaluation on data in which tests are missing for real reasons.")
H2("Motivation", "motivation")
P("Missing tests are not a rare exception. "
  f"Among the {NCO['n']:,.0f} adults we use from the US National Health and Nutrition Examination Survey (NHANES), the 2-h "
  f"glucose test is missing for {pc(1 - NCO['ogtt_present_y1'], 0)} of those with diabetes and "
  f"{pc(1 - NCO['ogtt_present_y0'], 0)} of those without. "
  "The two possible errors also have different costs. A missed case delays treatment; an unnecessary test costs money and a further "
  "visit. A useful system should therefore decide only when the available data support a decision, and otherwise name the "
  "test most likely to settle the case. It should also state how often it is wrong in a form that can be checked, for patients "
  "with and without diabetes separately and for each combination of available tests. Consider a 52-year-old with a fasting "
  "glucose of 112 mg/dL and no HbA1c. The system proposed here returns no decision, recommends HbA1c, and states that a result "
  "of 6.5% or more would indicate diabetes while a lower one would leave the case open. Recent studies list related items as future "
  "work: foundation models and counterfactual explanations [4], external validation and subgroup auditing [6], and validation on "
  "real clinical data [7], [8]. This paper keeps the research problem, dataset and baseline of [2] and takes up these points. "
  "Figure {framework} shows the complete framework, from the data to the deployed service.")
FIG("fig0_framework.png", "framework", "Overview of the research framework. Blue: from the data to the triage decision. Orange: how "
    "the method is evaluated and how it is delivered as a tested service.")
H2("Contributions", "contributions")
P("The main contributions are:", indent=False)
LIST("enumerate", (
    "**A controlled account of robustness to missing tests.** We explain why the baseline fails without HbA1c and use matched "
    "controls, including the tabular foundation model TabPFN [19], to show that the repair comes from the training procedure and "
    "not from the Transformer.",
    "**Missingness-conditional conformal triage.** Each pattern of missing inputs receives its own class-specific thresholds, so "
    "that the stated coverage holds for that pattern. Undecided records receive a recommendation for the next test.",
    "**A correction for sequential testing.** We show that following such recommendations step by step breaks the coverage "
    "guarantee, and restore it by splitting the error budget across stages.",
    "**Decision intervals for the missing test.** For an undecided record, the system reports which results of the recommended "
    "test would lead to which decision, so that the advice can be checked against clinical cut-offs.",
    "**Coverage when clinicians choose the tests.** We show that pattern-specific calibration fails when tests are ordered because "
    "of earlier results, and repair it with weights estimated from ordering records, without diagnoses.",
    "**External validation with real missing tests.** The model is applied to NHANES 2011–2016 without retraining, and coverage is "
    "audited by sex and ethnicity.",
    "**A reproducible deployment.** The method is delivered as a containerised web service whose output is tested against the "
    "research code on every change."))
P("Section {related} reviews related work. Section {method} describes the method and Section {results} the results. "
  "Section {deployment} presents the deployment pipeline, Section {limitations} the limitations and future work, and "
  "Section {conclusion} concludes.")

# ------------------------------------------------------------------ 2
RELATED_START = len(OUT)
H1("Related Work", "related")
P("We group earlier work by the question it answers: how diabetes is predicted from tabular data, how far such predictions can be "
  "trusted, what to do when values are missing, which test to order next, and how models are validated and delivered. "
  "Table {literature} compares the most relevant studies.")
H2("Tabular models for diabetes prediction", "rw-models")
P("TabTransformer embeds each categorical feature, passes the embeddings through Transformer encoder layers, concatenates the "
  "result with the numerical features and classifies with a multilayer perceptron (MLP) [3]. Its authors report better ROC-AUC "
  "than plain MLPs under simulated noise and missing values, but did not examine calibration or clinical use. Al Khaidar and "
  "Kurnia [2] applied the architecture to the dataset used here, with nine features, four of them categorical. Their article does "
  "not state the split, the number of epochs or the seed, and it evaluates complete records only. Mukherjee and De [4] combined "
  "TabTransformer with SHAP and LIME explanations for Internet-of-Things monitoring and reported 94.5% accuracy on 768 records of "
  "the Pima dataset. The inputs of that dataset are all numerical, which leaves self-attention over categorical features little "
  "to work with. Tiwari *et al.* [31] compared classical and attention-based models for several diabetes classes on larger data. "
  "None of these studies asks whether attention is needed at all; our controls address that question directly.")
P("Other studies improve the inputs rather than the model. Natarajan *et al.* [5] combine four statistical filters in an adaptive "
  "ensemble and report stable selections. Chen *et al.* [6] reduce 46 features to eight by consensus voting and classify with a "
  "soft-voting ensemble. Netayawijit *et al.* [32] balance classes with SMOTE and explain a random forest with SHAP. These studies "
  "use between 768 and 1,879 records, so their high accuracies are hard to compare with results on larger samples. Comparison is "
  "also affected by leakage. Syahla *et al.* [34] report 99.6% accuracy for diabetes stage on the dataset used here; in our "
  "audit, this fell to 91.7% once the diagnosis and risk-score columns were removed from the inputs. We exclude such columns from "
  "the start. On general tabular benchmarks, tree ensembles remain a strong reference that deep models often do not exceed [9], "
  "and pretrained tabular foundation models such as TabPFN now compete with both on small samples [19]. We include both as "
  "controls.")
H2("Calibration and uncertainty", "rw-calibration")
P("A risk estimate is useful only if it matches observed frequencies. Temperature scaling corrects overconfident neural networks "
  "with a single parameter [11]. Della Corte *et al.* [33] apply Platt scaling and isotonic regression to leakage-safe models of "
  "incident diabetes on hospital records and report an AUROC of about 0.70, a reminder that prediction before diagnosis is much "
  "harder than agreement with diagnostic tests. They also judge the models by Brier score and decision curves, not only by "
  "ranking. Rossi *et al.* [7] calibrate tree ensembles, lower the decision threshold from 0.5 to 0.389 to miss fewer cases, and "
  "validate on NHANES. Khan "
  "*et al.* [8] report calibration curves together with SHAP values. None of the three tests how calibration changes when a test "
  "is missing at the time of use. A single threshold, however carefully chosen, also forces a decision for every patient, even "
  "when the record does not contain enough information for one.")
P("Conformal prediction replaces a probability with a set of labels that contains the true one at a chosen rate, for any model, "
  "provided that calibration and test data are exchangeable [12], [13]. When the distribution of the inputs changes, weighting "
  "calibration records by a density ratio restores the guarantee [23]. Equalised coverage asks for the stated rate within each "
  "demographic group [26]. For diabetes, Matabuena *et al.* [27] build conformal sets that respect the survey design of NHANES, "
  "again on complete records.")
H2("Missing values", "rw-missing")
P("For prediction, imputation followed by a sufficiently flexible learner can be optimal for almost any imputation function, "
  "provided that the learner is trained on imputed data [10]. The condition matters: a model trained on complete records and given "
  "imputed values at test time has no such guarantee, and this is how the baseline of [2] would have to be used. In the "
  "Pima dataset, zeros stand for values that were not measured; [4] and [8] replace them during preparation, so the model and its "
  "user never see that a value was missing. Huang *et al.* [3] did test TabTransformer with missing values, but on general "
  "tables and by ROC-AUC alone. A model can keep its ranking and still give misleading probabilities.")
P("For uncertainty, "
  "Zaffran *et al.* [14] showed that conformal coverage can differ greatly between missingness patterns even when it holds on "
  "average, and proposed calibrating on data masked in the same way as the test record. They later showed that coverage for "
  "every pattern cannot be obtained without assumptions on the data [20]. Fan *et al.* [21] treat values that are missing at "
  "random or not at random, and Kong *et al.* [22] add fairness across groups. Our calibration step applies the principle of [14] "
  "to binary classification with class-specific thresholds. The evaluations in these papers use one prediction per record. "
  "They do not consider that a missing value can be measured, after which the model is applied again.")
H2("Choosing and explaining the next test", "rw-next")
P("Active feature acquisition studies which feature to measure next for a given instance [15]. Conformal set size has been used "
  "to decide when more data are needed [16], and reinforcement learning has been used to learn acquisition policies [17]. The aim "
  "is usually to balance accuracy against cost. How stopping at the first decisive answer affects a promised error rate is a "
  "separate question, related to the known problem of repeated significance testing. In our setting the effect is large enough "
  "to matter: without a correction, the error rate is 1.7 to 2.0 times the stated one "
  "(Section {sequential}). We also find that a simple fixed order of tests does as well as a policy trained per patient, which "
  "keeps the recommendation easy to explain.")
P("Explanations have a similar blind spot. Counterfactual explanations state how inputs would have to change for a prediction to "
  "change [24], and algorithmic recourse has been extended to records with missing values [25]. Both explain the decision for the "
  "values that were measured. We explain a *missing* value instead: which result of the unmeasured test would settle the case. This "
  "tells a clinician before the test is ordered whether it can change the decision at all.")
H2("External validation and reproducible delivery", "rw-delivery")
P("NHANES is a common source of real diabetes data. It has been used for external validation [7], for neural networks with survey "
  "weights [27] and for three-class prediction [28]. In that survey the glucose tolerance test is missing for a reason, since "
  "people on diabetes medication do not receive it, but these studies do not use this pattern to test their methods. "
  "Delivery is a separate gap. Containers fix the software environment of an analysis [35], and the practice known as MLOps adds "
  "automated testing, deployment and monitoring of models [36]. The diabetes studies in Table {literature} concentrate on the "
  "model; none is centred on showing that a deployed version behaves as the evaluated one. The question is practical, because a "
  "service is often written in another language or with other library versions than the experiments. We therefore treat the "
  "comparison between the service and the research code as an automated test, and describe it in Section {deployment}.")
H2("Position of this work", "rw-position")
P("The individual components used here are established: robust training, conformal calibration, density-ratio weighting and test "
  "ordering. We are not aware of earlier work that combines pattern-specific conformal calibration with test ordering for "
  "diabetes, or that measures how ordering tests until the answer is decisive affects coverage in this setting. The contribution "
  "is this combination, the correction for sequential use, the treatment of tests ordered by clinicians, and an evaluation with "
  "matched controls and real missing tests. The last row of Table {literature} summarises the difference.")
TABLE("literature", "Comparison of related studies with this work. “Missing inputs” describes how the study handles values that are "
      "missing when the model is applied.",
      ["Study", "Data (records)", "Method", "Reported result", "Calibration or guarantee", "Missing inputs", "Next test"],
      [["Al Khaidar and Kurnia [2]", "Kaggle (100,000)", "TabTransformer", "Accuracy 82.55%, AUC 0.901", "None", "Not studied", "No"],
       ["Huang *et al.* [3]", "15 public tables", "TabTransformer", "Higher AUC than MLP", "None", "AUC under simulated gaps", "No"],
       ["Mukherjee and De [4]", "Pima (768), UCI (520)", "TabTransformer, SHAP, LIME", "Accuracy 94.5% (Pima)", "None", "Median imputation", "No"],
       ["Natarajan *et al.* [5]", "Pima (768)", "Ensemble feature selection, XGBoost", "Accuracy 89.2%, AUC 0.93", "None", "Not studied", "No"],
       ["Chen *et al.* [6]", "Kaggle (1,879)", "Consensus selection, soft voting", "Accuracy 92.6%, AUC 0.948", "None", "Not studied", "No"],
       ["Netayawijit *et al.* [32]", "Kaggle (1,500)", "SMOTE, random forest, SHAP", "Accuracy 96.9%, AUC 0.998", "None", "Not studied", "No"],
       ["Della Corte *et al.* [33]", "MIMIC-IV", "Logistic regression, random forest", "AUROC about 0.70", "Platt, isotonic", "Not studied", "No"],
       ["Rossi *et al.* [7]", "Pima and BRFSS (442,224), NHANES", "Tree ensembles, SHAP", "AUC 0.842; NHANES 0.826", "Isotonic", "Not studied", "No"],
       ["Khan *et al.* [8]", "Pima (768)", "XGBoost, SHAP", "Accuracy 94%", "Calibration curves", "Zeros imputed", "No"],
       ["Zaffran *et al.* [14]", "General benchmarks", "Conformal prediction", "Coverage per pattern", "Conformal", "Calibrated per pattern", "No"],
       ["Matabuena *et al.* [27]", "NHANES", "Neural networks", "Survey-weighted sets", "Conformal", "Complete records", "No"],
       ["**This work**", f"Kaggle (100,000), NHANES ({NCO['n']:,.0f})", "Robust TabTransformer, conformal triage",
        f"Accuracy {pc(C.loc[('drop_hba1c', 'A4'), 'accuracy_mean'])} without HbA1c; coverage {pc(u10.coverage)} at 90% target",
        "Conformal, per class and pattern", "Trained and calibrated per pattern; informative ordering", "Yes, with decision intervals"]],
      [2.6, 2.4, 2.8, 2.8, 2.2, 2.5, 1.7], "Results are as reported by the authors on different data and are not directly comparable.",
      left_cols=range(7), size="\\footnotesize")

# ------------------------------------------------------------------ 3
METHOD_START = len(OUT)
H1("Method", "method")
P("Figure {pipeline} shows how one record is processed. The following sections describe the data, the network, the calibration "
  "and the recommendation of the next test, and then the evaluation.")
FIG("fig1_pipeline.png", "pipeline", "Triage with an incomplete record. Thresholds depend on which inputs are missing; "
    "undecided records return with one more test.")
H2("Dataset", "data")
P("We use the public Kaggle dataset of [2]: 100,000 records with 31 columns, no missing values and a diabetes prevalence of "
  "60.0%. The target is *diagnosed_diabetes*. Two columns are excluded because they leak the target: *diabetes_stage* and "
  "*diabetes_risk_score*.")
P("An audit indicates that the data are at least partly synthetic. Every record with HbA1c ≥ 6.5% or fasting glucose ≥ 126 "
  "mg/dL, which are cutoffs of the American Diabetes Association (ADA) [18], is labelled diabetic. Adding postprandial glucose "
  "≥ 200 mg/dL gives a simple rule that agrees with 92.11% of all labels. Nearly all remaining errors are patients labelled "
  "diabetic although all three values are below the cutoffs; they make up 16.5% of the below-cutoff group. This structure "
  "limits what any model can achieve, and we return to it when interpreting the results.")
H2("Data splits", "splits")
P("Each run divides the data into 70% training, 15% validation and 15% test sets (69,999, 15,001 and 15,000 records), "
  "stratified by the target. Experiments are repeated with three seeds (42, 101, 202), each of which draws a new split as well "
  "as a new initialisation. Scaling, imputation values, feature selection and the ordering policy are fitted on training data; "
  "calibration and thresholds on validation data. Test data are used only for the reported results.")
H2("Models and controls", "models")
P("**A0** is the baseline of [2]: nine features (four categorical, five numerical), four encoder layers with eight heads, "
  "embedding dimension 32, an MLP with hidden layers of 64 and 32 units, and median or mode imputation. It is trained on "
  "complete records.")
P("**A4** is the robust variant. A consensus of four feature selectors chooses seven or eight inputs depending on the seed. "
  "All seeds include family history, age, physical activity, BMI, fasting glucose, postprandial glucose and HbA1c; seed 42 adds "
  "systolic blood pressure and seed 101 adds LDL cholesterol. Each numerical input is paired with a flag stating whether it was "
  "measured, and a missing category has its own embedding. During training, on average 25% of samples stay unchanged, 55% lose "
  "inputs at random (at rates of 5–30%) and 20% lose one glycaemic test; corrupted samples also receive Gaussian noise of up to "
  "0.25 standard deviations (SD).")
P("A4 differs from A0 in features, flags and training data at the same time. To identify what matters, we train controls on the "
  "same inputs as A4: **MLP-aug**, which is A4 with the Transformer encoder removed; **HGB-aug**, histogram gradient boosting "
  "with the same corruption; **LR-aug**, logistic regression with the same corruption and flags; **HGB-clean**, gradient "
  "boosting trained on complete records; and the **ADA rule** applied to whichever tests were measured. **TabPFN** v2 [19] "
  "is a pretrained Transformer that receives training records as context at prediction time and handles missing values "
  f"natively. On a CPU it takes about 30 ms per patient, so it is given {TP.n_test.iloc[0]:,} test patients per seed and "
  "3,000 training records as context, either complete (*TabPFN-clean*) or drawn from the corrupted copies used for HGB-aug "
  "(*TabPFN-aug*). A4 and HGB-aug are scored on the same patients for a paired comparison. The newer TabPFN-2.5 weights "
  "require a licence login and were not used.")
H2("Missingness-conditional conformal sets", "conformal")
P("Let $z(x,m)$ be the logit for a record $x$ with missingness pattern $m$. For each pattern, we apply $m$ to every "
  "validation record and compute one threshold per class. Let $n_1$ and $n_0$ be the numbers of diabetic and non-diabetic "
  "validation records, $z^{(k)}_1(m)$ the $k$-th largest logit among the diabetic records, $z^{(k)}_0(m)$ the $k$-th smallest "
  "logit among the non-diabetic records, and α the error level. The thresholds are")
EQ(r"  t_1(m) = z_1^{(\lceil (n_1+1)(1-\alpha)\rceil)}(m), \qquad t_0(m) = z_0^{(\lceil (n_0+1)(1-\alpha)\rceil)}(m).")
P("The prediction set contains “diabetic” if $z \\geq t_1(m)$ and “non-diabetic” if $z \\leq t_0(m)$. If calibration and test "
  "records are exchangeable and missingness does not depend on the patient, the true label is in the set with probability at "
  "least $1-\\alpha$ within each class and for each pattern. A set with one label is a decision; a set with both labels defers. "
  "Because thresholds act on the ranking of logits, they are unaffected by temperature scaling. With eight inputs there are 256 "
  "patterns, and all thresholds are computed in advance. The comparison method, *complete-record calibration*, uses the "
  "thresholds for complete records everywhere.", indent=False)
H2("Recommending the next test", "nexttest")
P("For a deferred record, we recommend the missing glycaemic test with the highest *resolution rate*: the share of deferred "
  "training records with the same pattern that become decided once that test is added. The record is then re-evaluated, for at "
  "most $K=4$ assessments (no tests, then one, two and three).")
P("This creates a problem. Each assessment is valid on its own, but the procedure stops at the first one that looks decisive, "
  "so errors accumulate. We compare two corrections. The *union bound* runs each stage at level $\\alpha/K$. For a testing order "
  "fixed in advance, the final set $C$ is one of the $K$ stage sets $C_k$, so")
EQ(r"  P(y \notin C) \;\leq\; \sum_{k=1}^{K} P(y \notin C_k) \;\leq\; K \cdot \frac{\alpha}{K} \;=\; \alpha,")
P("which restores the guarantee. The *tuned* variant chooses the largest per-stage level that reaches the target on a held-out "
  "half of the validation set. It is less conservative but has no formal guarantee.", indent=False)
H2("Decision intervals for the missing test", "intervals")
P("For a deferred record we scan the recommended test $j$ over its valid range, in steps of 0.05% for HbA1c and 1 mg/dL for "
  "glucose, with all other inputs as entered and other missing tests still missing. Each value $v$ gives a logit "
  "$z(x, x_j = v)$ and the thresholds of the pattern the record will have once $j$ is measured. The result is a list of "
  "value intervals labelled “low risk”, “still undecided” or “diabetes likely”. Because the intervals are computed with "
  "the same network and thresholds that will be applied after the test, they inherit the coverage guarantee and contain no "
  "approximation beyond the grid step. The API returns them with every recommendation, and the service uses the stage level "
  "$\\alpha/K$ of Section {nexttest}.")
H2("Tests ordered by clinicians", "ordering")
P("The calibration in Section {conformal} imposes each pattern on every validation record. This assumes that patients who arrive "
  "with a given pattern resemble all other patients. In practice, HbA1c is often ordered *because* fasting glucose was high. We "
  "simulate such ordering separately on each split. Let $\\sigma$ be the logistic function and $\\tilde{z}$ a standardised value. "
  "Fasting plasma glucose (FPG) is measured with probability "
  "$\\sigma(1 + 0.5\\,\\tilde{z}_{\\mathrm{age}} + 0.5\\,\\tilde{z}_{\\mathrm{BMI}})$. HbA1c is ordered with probability "
  "$\\sigma(-1.5 + 0.15\\,(\\mathrm{FPG} - 105))$ if FPG is known and "
  "$\\sigma(-0.5 + 0.8\\,\\mathrm{family\\ history} + 0.5\\,\\tilde{z}_{\\mathrm{BMI}})$ otherwise. "
  "Postprandial glucose is ordered with probability 0.5 if FPG is between 100 and 125 mg/dL and HbA1c is not already ≥ 6.5%, "
  "and 0.05 otherwise. Ordering depends only on observed values, so tests are missing at random but not completely at random.")
P("Within a pattern $m$, the patients then differ from the whole population only in their observed inputs, which is a "
  "covariate shift. Following [23], each validation record $i$ receives the weight $\\hat{\\pi}_m(x_i)$, an estimate of the "
  "probability of arriving with pattern $m$ given the inputs observed under $m$. The estimate comes from a gradient-boosting "
  "classifier trained on the training split’s ordering records, which need no diagnosis. For a test record $x$, the threshold "
  "for class 0 becomes")
EQ("  t_0(x;m) = \\min\\Big\\{ s : \\sum_{i:\\,y_i=0,\\; z_i \\leq s} \\hat{\\pi}_m(x_i) \\;\\geq\\; (1-\\alpha)\n"
   "    \\Big[ \\sum_{i:\\,y_i=0} \\hat{\\pi}_m(x_i) + \\hat{\\pi}_m(x) \\Big] \\Big\\},")
P("and analogously for class 1. With equal weights it reduces to Section {conformal}. We compare this *weighted* calibration with "
  "*imposed* calibration (Section {conformal}) and with an *oracle* that calibrates only on validation patients who really arrived "
  "with pattern $m$, which would require labelled data from the clinic. Each method is evaluated at arrival and along the full "
  "sequential path with the union bound.", indent=False)
H2("External validation on NHANES", "nhanes-method")
P(f"We use NHANES 2011–2012, 2013–2014 and 2015–2016 [29]: {NCO['n']:,.0f} examined, non-pregnant adults aged 20 or more "
  "in the morning fasting subsample, all with HbA1c and fasting glucose. The outcome is total diabetes as defined in US "
  "surveillance [30]: a self-reported diagnosis, HbA1c ≥ 6.5% or fasting glucose ≥ 126 mg/dL "
  f"(prevalence {pc(NCO['prevalence'])}). The 2-h oral glucose tolerance test (OGTT) stands in for postprandial glucose and is "
  "not part of the outcome, so the outcome does not depend on whether it was done. Among other exclusions, NHANES did not give "
  f"the OGTT to people taking insulin or oral diabetes medication, so it is missing for {pc(1 - NCO['ogtt_present_y1'], 0)} of adults with diabetes and "
  f"{pc(1 - NCO['ogtt_present_y0'], 0)} of those without. This is real missingness that depends on the outcome. The other "
  "inputs are mapped to the A4 features; physical activity is the weekly sum of minutes over work, transport and leisure.")
P("The seed-42 A4 network is applied without retraining (*A4-transfer*), with inputs clipped to the ranges of the Kaggle "
  f"training data; {pc(NCO['outside_kaggle_range_physical_activity_minutes_per_week'], 0)} of activity values and "
  f"{pc(NCO['outside_kaggle_range_bmi'], 0)} of BMI values lie outside them. As a reference, gradient boosting is trained on "
  "NHANES with the same augmentation (*HGB-NHANES*). Conformal thresholds come from four sources: Kaggle validation data "
  "(pure transfer), all NHANES validation records together (*marginal*), the OGTT masked for every validation record "
  "(*imposed*), or only validation records with the same real OGTT status (*pattern*). Further tests are removed as in "
  f"Section {{coverage}}. Because the cohort is small, results are averaged over {N_SPLITS} random 50/25/25 splits. Survey weights are "
  "not used, so the numbers describe the sample, not the US population.")
H2("Coverage by sex and ethnicity", "fairness-method")
P("Neither sex nor ethnicity is a model input, so pattern-specific sets promise coverage only on average over groups. For "
  "every missingness pattern, class and group, we compare test coverage with the target using a one-sided binomial test and "
  "control the false discovery rate with the Benjamini–Hochberg procedure. We also calibrate separately per group, as "
  "equalised coverage proposes [26]. The audit is repeated on NHANES, which records sex and ethnicity as self-reported.")
H2("Evaluation", "evaluation")
P("We measure accuracy and ROC-AUC under random missingness (10–30%), removal of specific tests, and Gaussian noise, and compare "
  "paired predictions with McNemar’s test. For triage we report coverage (the share of patients whose true label is in the final "
  "set), the decided rate, the mean number of tests ordered, and the share of high-risk and low-risk decisions that are correct. "
  f"Values are means over three seeds, or over {N_SPLITS} splits for NHANES, unless stated otherwise.")

# ------------------------------------------------------------------ 4
H1("Results and Discussion", "results")
H2("Reproduction of the baseline", "reproduction")
a42 = rd("multiseed_a0_vs_a4_per_seed.csv").query("model=='A0_Baseline_Uncal' and scenario=='clean' and seed==42").iloc[0]
KEYS = ("accuracy", "roc_auc", "precision_1", "recall_1", "f1_1")
TABLE("baseline", "Baseline TabTransformer on complete records",
      ["Source", "Accuracy", "ROC-AUC", "Precision", "Recall", "F1-score"],
      [["Reported in [2]", "0.8255", "0.9009", "0.8637", "0.8420", "0.8527"],
       ["Our reproduction, A0 (seed 42)"] + [f"{a42[k]:.4f}" for k in KEYS],
       ["Our reproduction, A0 (three seeds)"] + [f"{A0.loc['clean', k]:.4f}" for k in KEYS],
       ["ADA rule, no learning", f"{C.loc[('clean', 'ADA_rule'), 'accuracy_mean']:.4f}", "–", "–",
        f"{C.loc[('clean', 'ADA_rule'), 'recall_1_mean']:.4f}", "–"]],
      [5.6, 2.1, 2.1, 2.1, 2.1, 2.1], "Precision, recall and F1-score are for the diabetic class.")
P("Our reproduction is more accurate than the published result (Table {baseline}). The original article does not state its split, batch "
  "size, number of epochs or seed, so we cannot identify the cause and do not claim the difference as an improvement. The more "
  f"useful comparison is with the ADA rule, which reaches {acc('clean', 'ADA_rule')} without any training. On complete records "
  "of this dataset, learned models mainly rediscover the diagnostic cutoffs. Their possible value lies in records where those "
  "measurements are missing.")

H2("What makes the model robust", "robust")
P(f"When HbA1c is removed, A0 drops to {pc(A0.loc['drop_hba1c', 'accuracy'], 2)}, about the share of diabetic patients in the "
  "data. The median HbA1c is 6.52%, just above the 6.5% cutoff, so imputing it makes nearly every patient look diabetic. "
  f"HGB-clean also falls to {acc('drop_hba1c', 'HGB_clean')}: it accepts missing values natively but never saw any during "
  f"training. A4 retains {acc('drop_hba1c', 'A4')} (Figure {{controls}}).")
FIG("fig2_controls.png", "controls", "Accuracy under corruption. Orange: trained on complete records. Blue: trained with simulated "
    "missingness and noise.", 0.76)
ROWS = [("clean", "No corruption"), ("mcar_20", "20% missing at random"), ("drop_hba1c", "HbA1c missing"),
        ("drop_glucose_and_hba1c", "HbA1c + fasting missing"), ("noise_0.25", "Noise, 0.25 SD"),
        ("mcar_20_noise_0.25", "20% missing + noise")]
rows = []
for s, n in ROWS:
    v = [A0.loc[s, "accuracy"]] + [C.loc[(s, m), "accuracy_mean"]
                                   for m in ("A4", "MLP_aug", "HGB_aug", "LR_aug", "HGB_clean", "ADA_rule")]
    best = max(f"{100 * x:.2f}" for x in v)
    rows.append([n] + [f"**{100 * x:.2f}**" if f"{100 * x:.2f}" == best else f"{100 * x:.2f}" for x in v])
TABLE("controls", "Test accuracy (%) of the models and controls, mean of three seeds",
      ["Scenario", "A0", "A4", "MLP-aug", "HGB-aug", "LR-aug", "HGB-clean", "ADA rule"], rows,
      [4.4, 1.6, 1.6, 1.9, 1.9, 1.7, 2.1, 1.8],
      "Bold marks the highest value in each row. A0 uses nine features; the other models use the consensus features.")
P(f"The controls show that the Transformer is not responsible for this robustness (Table {{controls}}). MLP-aug stays within "
  f"{100 * gap_mlp:.2f} percentage points of A4’s mean accuracy and within {gap_auc:.4f} of its ROC-AUC in all {len(SCEN)} "
  f"scenarios tested. Of {len(mcn)} McNemar tests between the two, {n_sig} give *p* < 0.05, and "
  f"{n_bonf} remains significant after Bonferroni correction, so any difference is small. HGB-aug matches A4 when "
  "specific tests are missing, is slightly better on complete and randomly incomplete records, and is slightly worse under noise.")
P("There is a structural reason. Feature selection leaves A4 with a single categorical input, family history. Self-attention "
  "over one token has nothing to relate it to, so the encoder, which holds "
  f"{100 * enc['encoder_params'] / enc['total_params']:.0f}% of the model’s parameters, reduces to a lookup table with three rows "
  "(no, yes, missing). Replacing it with such a table changes no test logit by more than $10^{-5}$. The practical conclusion is that "
  "the training recipe should be adopted, and that the choice of architecture is secondary.")
rows = []
for s_, n_ in ROWS:
    v = [TPm.loc[(s_, m), "accuracy"] for m in ("A4", "HGB_aug", "TabPFN_clean", "TabPFN_aug")]
    best = max(f"{100 * x:.2f}" for x in v)
    rows.append([n_] + [f"**{100 * x:.2f}**" if f"{100 * x:.2f}" == best else f"{100 * x:.2f}" for x in v])
TABLE("tabpfn", f"Paired comparison with TabPFN on {TP.n_test.iloc[0]:,} test patients per seed, accuracy (%)",
      ["Scenario", "A4", "HGB-aug", "TabPFN-clean", "TabPFN-aug"], rows, [5.0, 2.2, 2.2, 2.6, 2.6],
      "Bold marks the highest value in each row. TabPFN receives 3,000 training records as context.")
tp_aug = TP[TP.model == "TabPFN_aug"]
tp_cl = TP[TP.model == "TabPFN_clean"]
tp_sig = int((tp_aug.mcnemar_p_vs_A4 < 0.05 / len(tp_aug)).sum())
tp_gap = (TPm.xs("TabPFN_aug", level="model").accuracy - TPm.xs("A4", level="model").accuracy).abs().max()
P("A pretrained foundation model leads to the same conclusion (Table {tabpfn}). Given complete records as context, TabPFN accepts "
  "missing values natively, yet without HbA1c it collapses like A0: "
  f"{pc(TPm.loc[('drop_hba1c', 'TabPFN_clean'), 'accuracy'], 2)} accuracy and ROC-AUC "
  f"{TPm.loc[('drop_hba1c', 'TabPFN_clean'), 'roc_auc']:.2f}, against {pc(TPm.loc[('drop_hba1c', 'A4'), 'accuracy'], 2)} "
  "for A4. Accepting a missing value is not the same as having seen records without it. Given the corrupted records as "
  "context, it is within "
  f"{100 * tp_gap:.2f} percentage points of A4 in every scenario, and {tp_sig} of {len(tp_aug)} McNemar tests remain "
  "significant after Bonferroni correction. What the model is shown during training matters more than which model it is.")

H2("Coverage when tests are missing", "coverage")
P("Calibrating on complete records is adequate only while HbA1c is present (Figure {coverage}). Without HbA1c, coverage for patients "
  f"without diabetes falls to {pc(hb.loc[CC, 'coverage_0'])}, and with all three glycaemic tests missing to "
  f"{pc(all3.loc[CC, 'coverage_0'])}: almost everyone is confidently labelled diabetic. Coverage for patients with diabetes rises "
  "at the same time, so the average understates the failure. Pattern-specific calibration brings both classes to between "
  f"{pc(pcal.min())} and {pc(pcal.max())} for every combination.")
FIG("fig3_coverage.png", "coverage", "Coverage by class at a 95% target for each combination of missing glycaemic tests (model A4).",
    0.94)
P(f"The correction is paid for in deferrals. At the 95% target, {pc(hb.loc[PCAL, 'decided_rate'])} of patients are decided "
  f"without HbA1c and {pc(all3.loc[PCAL, 'decided_rate'])} without any glycaemic test, compared with "
  f"{pc(L.loc[(0.05, 'A4', 'none', PCAL), 'decided_rate'])} when all are available. A robust model still matters: with the same "
  "calibration, A0 without HbA1c also reaches its target coverage but decides only "
  f"{pc(L.loc[(0.05, 'A0', 'hba1c', PCAL), 'decided_rate'])} of cases. Conformal calibration makes the uncertainty of a weak "
  "model visible; it does not make the model useful.")
P("The effect also holds when inputs are missing at random. At 30% missingness, we grouped patients by class and by whether "
  "zero, one or two glycaemic tests were missing. The least-covered group has "
  f"{pc(R.loc[(0.05, 0.3, CC), 'worst_group_coverage'])} coverage with complete-record calibration and "
  f"{pc(R.loc[(0.05, 0.3, PCAL), 'worst_group_coverage'])} with pattern-specific calibration.")

H2("Ordering tests one at a time", "sequential")
P("Starting with no glycaemic test at the 95% target, HbA1c is the best first choice: it resolves "
  f"{pc(RR[(0.05, 'none', 'hba1c')], 0)} of deferred patients, compared with {pc(RR[(0.05, 'none', 'glucose_postprandial')], 0)} "
  f"for postprandial and {pc(RR[(0.05, 'none', 'glucose_fasting')], 0)} for fasting glucose. We also trained a patient-level "
  "policy that predicts the best test for each individual. Before any correction, it ordered "
  f"{O.loc[(0.05, 'no_labs', 'patient_level'), 'mean_tests_ordered']:.2f} tests per patient, compared with "
  f"{O.loc[(0.05, 'no_labs', 'pattern_level'), 'mean_tests_ordered']:.2f} for the fixed order HbA1c, fasting glucose, "
  "postprandial glucose, with no better coverage. We therefore use the simpler fixed order.")
rows = []
for al in (0.10, 0.05):
    for m, n in (("naive", "uncorrected"), ("tuned", "tuned"), ("union_bound", "union bound"), ("order_everything", "order all tests")):
        q = Q.loc[(al, "no_labs", m)]
        rows.append([f"{100 * (1 - al):.0f}% target, {n}", pc(q.coverage), pc(q.decided_rate), f"{q.mean_tests_ordered:.2f}",
                     pc(q.ppv), pc(q.npv)])
TABLE("sequential", "Sequential test ordering, starting with no glycaemic test",
      ["Procedure", "Coverage", "Decided", "Tests per patient", "High-risk calls correct", "Low-risk calls correct"], rows,
      [4.8, 2.0, 2.0, 2.4, 2.8, 2.8])
P(f"Without correction, stopping at the first decisive answer reduces coverage to {pc(n10.coverage)} at the 90% target and to "
  f"{pc(n05.coverage)} at the 95% target (Table {{sequential}}, Figure {{sequential}}). The error rate is then {(1 - n10.coverage) / 0.10:.1f} and "
  f"{(1 - n05.coverage) / 0.05:.1f} times the stated one. The union bound restores coverage to {pc(u10.coverage)} and "
  f"{pc(u05.coverage)}, with {u10.mean_tests_ordered:.2f} and {u05.mean_tests_ordered:.2f} tests per patient instead of three. It "
  f"is conservative: the tuned variant reaches {pc(t10.coverage)} at the 90% target with {t10.mean_tests_ordered:.2f} tests and "
  "decides more patients, but without a guarantee. Ordering every test decides more patients than either correction, so the "
  "saving in tests has a price in deferrals.")
FIG("fig4_sequential.png", "sequential", "Coverage against the number of tests ordered. Dashed lines mark the target.", 0.91)
P("Coverage should not be read as the probability that a decision is correct. With the union bound at the 90% target, "
  f"{pc(u10.ppv)} of high-risk decisions are correct but only {pc(u10.npv)} of low-risk decisions, and only "
  f"{pc(u10.ruled_out_0)} of patients without diabetes receive a low-risk decision at all. The reason is the group described in "
  "Section {data}, whose glycaemic values look normal although they are labelled diabetic. On these data, the method can support "
  "ruling diabetes in, but it cannot safely rule it out.")

H2("Explaining a deferral", "explain")
P("Decision intervals show what the recommended test can and cannot achieve (Figure {intervals}, Table {intervals}). For deferred patients whose "
  "next test is HbA1c, the lowest value that gives “diabetes likely” has a median of "
  f"{di_f.high_cut_median:.2f}% (5th–95th percentile {di_f.high_cut_p05:.2f}–{di_f.high_cut_p95:.2f}%). When fasting glucose "
  f"is the missing test, the median is {di_h.high_cut_median:.0f} mg/dL. Neither value was given to the model; both coincide "
  "with the ADA thresholds of 6.5% and 126 mg/dL [18]. For postprandial glucose the median is "
  f"{di_b.high_cut_median:.0f} mg/dL, above the ADA value of 200, and the spread is wide.")
FIG("fig6_intervals.png", "intervals", "Decision intervals at a 90% target (seed 42). Left and centre: the lowest value of the "
    "missing test that gives “diabetes likely”, per deferred patient. Right: where the true value of the test falls, mean of "
    "three seeds.", 0.97)
rows = []
for k, n_ in (("no_labs", "No glycaemic test → HbA1c"), ("fasting_only", "Fasting glucose → HbA1c"),
              ("hba1c_only", "HbA1c → fasting glucose"), ("hba1c_fasting", "HbA1c + fasting → postprandial")):
    d_ = DI.loc[(0.10, k)]
    rows.append([n_, pc(d_.deferred_rate, 0), pc(d_.has_low_region, 0), pc(d_.land_low), pc(d_.land_gap), pc(d_.land_high),
                 pc(d_.ppv_if_high), pc(d_.npv_if_low)])
TABLE("intervals", "Decision intervals at a 90% target, mean of three seeds",
      ["Labs measured → recommended test", "Deferred", "Low-risk value exists", "True value: low risk", "Undecided",
       "Diabetes likely", "Correct if likely", "Correct if low risk"], rows,
      [3.9, 1.6, 1.9, 1.8, 2.2, 1.8, 1.9, 1.9],
      "Shares from “True value” onwards refer to deferred patients. The last two columns give the share of patients with that "
      "result whose label agrees with it.")
P("The intervals are also informative when they are empty on one side. A low-risk value exists for only "
  f"{pc(di_f.has_low_region, 0)} of patients deferred with fasting glucose alone, so for the others no HbA1c result can rule "
  "diabetes out. Once HbA1c is known, the next glucose test rarely settles the case: for "
  f"{pc(di_h.land_gap, 0)} of deferred patients the true fasting glucose falls in the undecided interval. The system can say "
  "this before the test is ordered. In "
  f"{pc(min(DI.xs(0.10, level='alpha').monotone), 0)}–{pc(max(DI.xs(0.10, level='alpha').monotone), 0)} of cases the "
  "decision is monotone in the test value, and the intervals agree with re-submitting the record with the true value for "
  f"{pc(min(DI.xs(0.10, level='alpha').agreement_with_resubmission), 1)} or more of patients; the rest differ only because "
  "true values are rounded to the grid.")

H2("When clinicians choose the tests", "clinicians")
P("Under clinician ordering, imposed calibration fails in the clinically dangerous direction (Figure {informative}). Patients who arrive "
  "with fasting glucose alone are mostly those whose glucose looked normal, so the diabetic patients among them look healthier "
  f"than diabetic patients in general. Imposed calibration covers {pc(im_f['imposed'].coverage_1)} of them at a 90% target: "
  "for about one in four, “diabetic” is excluded from the set. Patients who arrive with all three tests were selected for borderline values, and "
  f"coverage falls to {pc(im_a['imposed'].coverage_0)} and {pc(im_a['imposed'].coverage_1)} for the two classes. Across "
  "patterns with at least 50 patients of each class, the worst class-wise coverage averages "
  f"{pc(IMW[(0.10, 'entry_only', 'imposed')])} with imposed calibration, {pc(IMW[(0.10, 'entry_only', 'weighted')])} with "
  f"weighting and {pc(IMW[(0.10, 'entry_only', 'oracle')])} with the oracle.")
FIG("fig7_informative.png", "informative", "Coverage at arrival when tests are ordered by simulated clinicians, 90% target, mean "
    "of three seeds. Rare patterns (below 1% of patients) are omitted.", 0.94)
P(f"Weighting restores {pc(im_f['weighted'].coverage_1)} for diabetic patients arriving with fasting glucose alone, close to "
  f"the oracle’s {pc(im_f['oracle'].coverage_1)}, without labelled data from the clinic. The price is fewer decisions: "
  f"{pc(im_f['weighted'].decided_rate)} of these patients are decided instead of {pc(im_f['imposed'].decided_rate)}. Along the "
  "full sequential path with the union bound, weighting gives "
  f"{pc(im_s['weighted'].coverage_1)} coverage of diabetic patients against {pc(im_s['imposed'].coverage_1)} without it, "
  f"with {im_s['weighted'].mean_tests_ordered:.2f} rather than {im_s['imposed'].mean_tests_ordered:.2f} extra tests. The "
  "guarantee requires that the ordering depends only on recorded values and that the propensity model is accurate; ordering "
  "based on unrecorded suspicion would break it.")

H2("External validation on NHANES", "nhanes")
SCN = (("real", "As recorded"), ("drop_hba1c", "HbA1c removed"), ("drop_fasting", "Fasting glucose removed"),
       ("drop_hba1c_fasting", "Both removed"), ("drop_all_labs", "No glycaemic test"))
rows = []
for k, n_ in SCN:
    rows.append([n_, f"{ND.loc[(k, 'A4_transfer'), 'roc_auc']:.3f}", f"{ND.loc[(k, 'HGB_aug'), 'roc_auc']:.3f}",
                 pc(ND.loc[(k, 'ADA_rule'), 'accuracy']),
                 pc(nworst(k, "A4_transfer", "kaggle")), pc(nworst(k, "HGB_aug", "marginal")),
                 pc(nworst(k, "HGB_aug", "imposed")), pc(nworst(k, "HGB_aug", "real"))])
TABLE("nhanes", f"NHANES 2011–2016 (n = {NCO['n']:,.0f}), mean of {N_SPLITS} splits",
      ["Glycaemic tests", "AUC A4-transfer", "AUC HGB-NHANES", "ADA rule accuracy", "Kaggle thresholds",
       "Marginal", "Imposed", "Pattern"], rows, [3.4, 1.9, 1.9, 1.9, 2.0, 1.8, 1.8, 1.8],
      "The last four columns give the lowest class-wise coverage over the two real OGTT patterns at a 90% target: “Kaggle "
      "thresholds” for A4-transfer, the others for HGB-NHANES. The OGTT is missing as recorded in every row.")
P(f"The Kaggle-trained network ranks NHANES patients well (Table {{nhanes}}): ROC-AUC {ND.loc[('real', 'A4_transfer'), 'roc_auc']:.3f} "
  f"with the recorded tests and {ND.loc[('drop_hba1c', 'A4_transfer'), 'roc_auc']:.3f} without HbA1c, against "
  f"{ND.loc[('real', 'HGB_aug'), 'roc_auc']:.3f} and {ND.loc[('drop_hba1c', 'HGB_aug'), 'roc_auc']:.3f} for a model trained "
  "on NHANES itself. Without any glycaemic test both are weak "
  f"({ND.loc[('drop_all_labs', 'A4_transfer'), 'roc_auc']:.2f} and {ND.loc[('drop_all_labs', 'HGB_aug'), 'roc_auc']:.2f}), "
  "which is expected for age, BMI, blood pressure, activity and family history alone. Thresholds carried over from Kaggle "
  f"keep coverage while fasting glucose is present ({pc(nworst('drop_hba1c', 'A4_transfer', 'kaggle'))} at worst without "
  f"HbA1c), but not without it ({pc(nworst('drop_fasting', 'A4_transfer', 'kaggle'))}). The ranking transfers; the "
  "thresholds have to be recalibrated on local records.")
nh_imp = NC.loc[("real", "HGB_aug", 0.10, "imposed", "ogtt_absent")]
nh_a4m = NC.loc[("real", "A4_transfer", 0.10, "marginal", "ogtt_absent")]
P("The real OGTT pattern reproduces the problem of Section {clinicians} with real data. Because most NHANES adults without an OGTT "
  "have diabetes, the model trained on NHANES learned that a missing OGTT signals diabetes, and non-diabetic adults without "
  "one receive higher scores than other non-diabetic adults. Calibrating once over all records therefore covers only "
  f"{pc(nh_marg.coverage_0)} of them. Calibrating within the real pattern gives {pc(nh_real.coverage_0)}, and imposed "
  f"calibration {pc(nh_imp.coverage_0)}, because masking the OGTT raises every validation record’s score in the same way. "
  "The Kaggle-trained network never saw this association and is less affected "
  f"({pc(nh_a4m.coverage_0)} with marginal calibration). Missingness that carries information helps prediction, but "
  "calibration must then condition on it.")

H2("Coverage by sex and ethnicity", "fairness")
cov_rng = (SGg.min(), SGg.max())
ng = NG[(NG.alpha == 0.10) & (NG.scenario == "real") & (NG.model == "HGB_aug")]
P(f"On the Kaggle data, group-level coverage at the 90% target ranges from {pc(cov_rng[0])} to {pc(cov_rng[1])}. Of "
  f"{SG_CELLS} tests of group, class and pattern, {SG_NOM} have *p* < 0.05, which is the number expected by chance, and "
  f"{SG_BH} remain significant after Benjamini–Hochberg correction. Calibrating separately per group did not help: with "
  "fewer records per threshold, it widened the spread. The dataset shows no coverage disparity, but this may reflect how it "
  "was generated.")
gi = ng.set_index(["group", "label"])
P("Real data show a modest disparity. On NHANES, coverage of HGB-NHANES with the recorded tests ranges from "
  f"{pc(ng.coverage.min())} to {pc(ng.coverage.max())} across groups. Asian adults without diabetes are over-covered "
  f"({pc(gi.loc[('Asian', 0), 'coverage'])}), while Black and Mexican American adults without diabetes "
  f"({pc(gi.loc[('Black', 0), 'coverage'])} and {pc(gi.loc[('Mexican American', 0), 'coverage'])}) and women with diabetes "
  f"({pc(gi.loc[('Female', 1), 'coverage'])}) fall slightly short of 90%. For Black adults without diabetes, the 95th "
  f"percentile over splits is {pc(gi.loc[('Black', 0), 'p95'])}, so the shortfall recurs in almost every split. The "
  f"splits share patients, so this is descriptive rather than a formal test. With {ng.n_test.min():.0f}–"
  f"{ng.n_test.max():.0f} test patients per group and class, "
  "calibrating per group, as equalised coverage requires, would need a larger cohort.")


# ------------------------------------------------------------------ 5
H1("Reproducible Deployment and Continuous Delivery Pipeline", "deployment")
P("A method that is meant to be used with incomplete records should be testable in the form in which it would be used. This section "
  "describes how the model is turned into a service and which checks stand between a change in the code and a running system. "
  "Figure {delivery} gives an overview and Table {software} lists the components. The code is available at "
  "https://github.com/231969-max/model-training-diabeties-ds-.")
FIG("fig8_delivery.png", "delivery", "Continuous integration and delivery pipeline. The three workflows run and report "
    "independently. The same Compose file starts the system on a laptop, in the integration workflow and on the server.")
H2("Service architecture", "architecture")
TABLE("software", "Software architecture.", ["Component", "Technology", "Role"],
      [["Frontend", "Angular 22, nginx 1.29", "Dashboard; forwards API requests to the backend, so one public port is enough"],
       ["Backend", "PHP 8.4, Apache", "REST API with JSON: /api/triage (this work), /api/predict (two baseline classifiers), "
        "/api/health; triage page"],
       ["Orchestration", "Docker Compose", "Builds both images; starts the frontend once the backend is healthy"],
       ["Continuous integration", "GitHub Actions", "Separate workflows for backend, frontend and the running containers"],
       ["Cloud", "AWS EC2, Ubuntu 24.04", "One setup script installs Docker and starts the system on port 80"],
       ["Configuration", "Ansible", "Installs and checks a metrics exporter in both containers"]],
      [3.2, 4.2, 9.4], left_cols=(0, 1, 2))
P("The experiments are written in Python, whereas the service is written in PHP and needs no Python at run time. This is possible "
  "because the trained models are small. The encoder of A4 reduces to a lookup table (Section {robust}), so the triage model is a "
  "JSON file with weights and 256 threshold pairs per coverage level. The trees of the baseline random forest are exported to a "
  "12 MB binary file. Reimplementing a model carries a risk: the deployed version may differ from the evaluated one without "
  "anyone noticing. We therefore store reference outputs of the Python code for 150 patient records and 200 randomly generated "
  "incomplete records. The test suite requires the PHP service to return the same classes, prediction sets and decision "
  "intervals, and the same probabilities to within $10^{-9}$.")
FIG("fig5_triage_screenshot.png", "screenshot", "Triage page served by the backend container. HbA1c and postprandial glucose are "
    "not measured, so the system defers, recommends HbA1c and lists which HbA1c results would decide the case.", 0.6)
H2("Continuous integration", "ci")
P("Changes are made on a branch and tested by three workflows that run independently, so that a failure points to its cause. The "
  "*backend* workflow runs 31 PHPUnit tests, including the comparison with Python, and the tests of the research code. The "
  "*frontend* workflow runs the Angular unit tests and the production build. The *integration* workflow builds the real images, "
  "starts them together and tests them from outside: nine HTTP checks of the pages, the API, its input validation and its "
  "cross-origin rules, and two browser tests that follow a user from the dashboard to a triage decision.")
H2("Containers, cloud and configuration", "cloud")
P("Both images use multi-stage builds, so package managers, tests and development tools stay out of the final image. "
  "The health endpoint loads every model file and returns an error if one cannot be read, and Compose does not start the frontend "
  "until it succeeds. On a server, a second Compose file publishes only the frontend, on port 80. A setup script for Ubuntu "
  "installs Docker, obtains the code and starts the system, and can be passed to a new EC2 instance as start-up data. "
  "On 20 December 2026 the script was run on a new t3.small instance in the Stockholm region, and the same nine HTTP checks and two browser tests passed against its public address.")
P("Monitoring is configured with Ansible, which connects to the running containers listed in an inventory file. The playbook "
  "installs a Prometheus node exporter, starts it and verifies that it returns metrics. It is idempotent: a second run reports no "
  "changes, and the integration workflow enforces this.")
H2("Verification", "verification")
P("We ran all checks on a local installation of the system. Both containers became healthy, all backend, frontend, HTTP and "
  "browser tests passed, and the second Ansible run reported no changes in either container. Over 200 sequential requests "
  "through the proxy on a laptop, the median response time was 12 ms for a baseline prediction and 14 ms for a triage decision "
  "with decision intervals. These checks show that the service builds, starts and returns what the research code returns. They "
  "are not evidence of clinical accuracy or of behaviour under load.")

# ------------------------------------------------------------------ 6
H1("Limitations and Future Work", "limitations")
H2("Limitations", "limits")
LIST("itemize", (
    "**Data.** The development dataset is at least partly synthetic and its labels largely follow diagnostic cutoffs. NHANES "
    "provides real records, but it is a cross-sectional survey, not a clinic, and survey weights were not used.",
    "**Circularity.** HbA1c and glucose define the diagnosis. Results with all tests available describe agreement with a "
    "diagnostic rule and not early prediction.",
    "**Ruling out.** "
    f"Only {pc(u10.npv)} of low-risk decisions are correct at the 90% target, so the method cannot be used to exclude diabetes.",
    "**Missingness.** Clinician ordering was simulated, and the weighted correction assumes that ordering depends only on "
    "recorded values. In NHANES the missing OGTT is real, but HbA1c and fasting glucose were removed by us.",
    "**Noise.** Conformal coverage was evaluated under missingness but not under measurement noise.",
    "**Scope.** TabPFN was evaluated on a subsample with the v2 weights, the NHANES groups are small, and the number of tests is "
    "the only cost considered. The ordering may change with other populations or prices.",
    "**Service.** The two baseline classifiers offered next to the triage model use all input columns, including the risk score "
    "that we exclude from the research models because it leaks the target. The deployed thresholds come from the Kaggle data and "
    "are not recalibrated for any clinic."))
H2("Future work", "future")
P("The most important next step is a prospective evaluation in a clinic, with the ordering of tests recorded as it happens. It "
  "would replace the simulated ordering of Section {ordering} and show whether unrecorded clinical suspicion breaks the weighted "
  "correction. Such a study would also allow thresholds to be recalibrated on local records, which the NHANES results show to be "
  "necessary.")
P("On the method, three extensions follow directly from the results. First, the recommendation could weigh the price, the delay "
  "and the burden of each test instead of counting tests. Second, the union bound is conservative; a less conservative correction "
  "with a formal guarantee would allow fewer deferrals. Third, low-risk decisions need further inputs or repeated "
  "measurements, because patients labelled diabetic with normal test values cannot be identified from the present ones. Coverage "
  "under measurement noise and in larger demographic groups should be tested as well.")
P("On the service, the exported metrics could be extended from the state of the host to that of the model: the frequency of each "
  "missingness pattern, the share of deferred records and, once diagnoses are known, the observed coverage. A change in any of "
  "them would signal that recalibration is due.")

# ------------------------------------------------------------------ 7
H1("Conclusion", "conclusion")
P("A TabTransformer trained on complete records is unsafe when HbA1c is missing: its accuracy falls to "
  f"{pc(A0.loc['drop_hba1c', 'accuracy'])}. Training with simulated missingness largely repairs this, and it does so equally well "
  "without the Transformer. Accuracy alone does not tell a user when to trust a result from an incomplete record. Calibrating "
  "conformal thresholds for each missingness pattern does, and it turns undecided cases into a recommendation for the next test. "
  "When those recommendations are followed step by step, the error budget must be divided across the steps; otherwise the stated "
  "coverage is lost. With that correction, the system orders "
  f"{u10.mean_tests_ordered:.1f} of three tests on average at a 90% target and meets its coverage target, but on these data it is "
  "suitable only for ruling diabetes in. For an undecided record, it can also state which result of the next test would decide "
  "the case, and the cut-offs it learned agree with the ADA thresholds.")
P("Two conditions matter in practice. When clinicians choose the tests, calibration must account for who receives which test; "
  "weighting by the ordering propensity does so without diagnoses. And a model trained on one population can transfer to another, "
  "as the NHANES results show, but its thresholds must be recalibrated on local records with their real missingness patterns. "
  "Delivering the method as a tested service, whose output is compared with the research code on every change, makes these claims "
  "checkable beyond the paper.")
OUT.append(r"""\section*{Data and code availability}
The Kaggle dataset, the exported models, the experiment outputs and all code are in the repository cited in
Section~\ref{sec:deployment}. NHANES files are public \cite{nhanes}.

\section*{Declaration of competing interest}
The author declares no competing interests.

\bibliographystyle{elsarticle-num}
\bibliography{references}

\end{document}
""")


def count(chunk):
    """Words of the running text of generated LaTeX, without tables, figures, citations and commands."""
    s = re.sub(r"\\begin\{(table|figure)\}.*?\\end\{\1\}", " ", "\n".join(chunk), flags=re.S)
    s = re.sub(r"\\(?:cite|label|ref|begin|end)\{[^}]*\}", " ", s)
    s = re.sub(r"\$.+?\$", " ", s.replace("\\%", "%"))
    return len(re.findall(r"[A-Za-z0-9][\w.,%'/-]*", re.sub(r"\\[a-z]+", " ", s)))


n_abstract, n_intro, n_related = (count([t]) if isinstance(t, str) else count(t) for t in (
    tex(ABSTRACT), OUT[SECTION_START:RELATED_START], OUT[RELATED_START:METHOD_START]))
print(f"Words: abstract {n_abstract}, introduction {n_intro}, related work {n_related}")
assert 200 <= n_abstract <= 250 and 800 <= n_intro <= 1000 and 1200 <= n_related <= 1800
with open(os.path.join(HERE, "latex", "main.tex"), "w", encoding="ascii", newline="\n") as f:
    f.write("\n".join(OUT))
