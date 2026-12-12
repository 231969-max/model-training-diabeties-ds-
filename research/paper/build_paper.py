"""Builds the paper (DOCX) in the layout of the base article. Result numbers are read from the experiment CSVs."""
import json
import os
import re

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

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

# ------------------------------------------------------------------ styles
LEFT, CENTER, JUST = WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.JUSTIFY
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(2)
st = doc.styles["Normal"]
st.font.name, st.font.size = "Times New Roman", Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after, st.paragraph_format.space_before = Pt(4), Pt(0)
for name, size in (("Title", 16), ("Heading 1", 11.5), ("Heading 2", 10.5)):
    s = doc.styles[name]
    s.font.size, s.font.bold = Pt(size), True
    rpr = s.element.get_or_add_rPr()
    rf = rpr.get_or_add_rFonts()
    for k in list(rf.attrib):
        if "Theme" in k:
            del rf.attrib[k]
    for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(k), "Times New Roman")
    for e in rpr.findall(qn("w:color")):
        rpr.remove(e)
    s.paragraph_format.space_before = Pt(0 if name == "Title" else 10)
    s.paragraph_format.space_after = Pt(4)
    s.paragraph_format.keep_with_next = True
border = doc.styles["Title"].element.pPr.find(qn("w:pBdr"))
if border is not None:
    doc.styles["Title"].element.pPr.remove(border)


def runs(p, text, size=None):
    """Inline markup: *italic*, **bold**, [[placeholder]] (highlighted)."""
    for tok in re.split(r"(\*\*.+?\*\*|\*.+?\*|\[\[.+?\]\])", text):
        if not tok:
            continue
        if tok.startswith("**"):
            r = p.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("*"):
            r = p.add_run(tok[1:-1]); r.italic = True
        elif tok.startswith("[["):
            r = p.add_run("[" + tok[2:-2] + "]"); r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        else:
            r = p.add_run(tok)
        if size:
            r.font.size = Pt(size)
    return p


def P(text, indent=True, align=JUST, size=None, container=None):
    p = runs((container or doc).add_paragraph(), text, size)
    p.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Cm(0.9)
    return p


def H1(t):
    doc.add_heading(t, 1)


def H2(t):
    doc.add_heading(t, 2)


def EQ(text):
    p = P(text, indent=False, align=CENTER)
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(3), Pt(6)


def LIST(style, items):
    for t in items:
        runs(doc.add_paragraph(style=style), t).alignment = JUST


def FIG(name, caption, width=16.0):
    p = doc.add_paragraph()
    p.alignment = CENTER
    p.paragraph_format.keep_with_next, p.paragraph_format.space_before = True, Pt(6)
    pic = p.add_run().add_picture(os.path.join(HERE, "figures", name), width=Cm(width))
    pic._inline.docPr.set("descr", caption)
    P(caption, indent=False, align=CENTER, size=9.5).paragraph_format.space_after = Pt(8)


def borders(cell, **kw):
    tc = cell._tc.get_or_add_tcPr()
    b = tc.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders")
        tc.append(b)
    for side, sz in kw.items():
        e = OxmlElement(f"w:{side}")
        for k, v in (("val", "single"), ("sz", str(sz)), ("color", "000000")):
            e.set(qn(f"w:{k}"), v)
        b.append(e)


def TABLE(caption, head, rows, widths, note="", left_cols=(0,)):
    c = P(caption, indent=False, align=CENTER, size=9.5)
    c.paragraph_format.keep_with_next, c.paragraph_format.space_before = True, Pt(6)
    t = doc.add_table(rows=1 + len(rows), cols=len(head))
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    for i, row in enumerate([head] + rows):
        trp = t.rows[i]._tr.get_or_add_trPr()
        trp.append(OxmlElement("w:cantSplit"))
        if i == 0:
            trp.append(OxmlElement("w:tblHeader"))
        for j, v in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Cm(widths[j])
            p = cell.paragraphs[0]
            runs(p, f"**{v}**" if i == 0 else str(v), 9)
            p.paragraph_format.space_after = p.paragraph_format.space_before = Pt(1)
            p.alignment = LEFT if j in left_cols else CENTER
            p.paragraph_format.keep_with_next = i < len(rows)
            if i == 0:
                borders(cell, top=8, bottom=6)
            elif i == len(rows):
                borders(cell, bottom=8)
    P(note, indent=False, size=8.5).paragraph_format.space_after = Pt(8)


fp = sec.footer.paragraphs[0]
fp.alignment = CENTER
for typ, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    r = fp.add_run()
    r.font.size = Pt(9)
    e = OxmlElement("w:fldChar" if typ else "w:instrText")
    if typ:
        e.set(qn("w:fldCharType"), typ)
    else:
        e.text = txt
    r._r.append(e)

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
doc.core_properties.title, doc.core_properties.author, doc.core_properties.comments = TITLE, "", ""
doc.add_paragraph(TITLE, style="Title").alignment = LEFT
P("[[Author names]]", indent=False)
P("[[Department, university, city; e-mail addresses]]", indent=False, size=9)

ft = doc.add_table(rows=1, cols=2)
ft.autofit = False
a, b = ft.rows[0].cells
a.width, b.width = Cm(3.8), Cm(13.2)
for c in (a, b):
    borders(c, top=6, bottom=6)
runs(a.paragraphs[0], "**Keywords**", 9)
for k in ("Diabetes mellitus", "TabTransformer", "Missing data", "Conformal prediction", "Test ordering",
          "Counterfactual explanation", "External validation", "NHANES", "Docker"):
    P(k, indent=False, align=LEFT, size=9, container=a).paragraph_format.space_after = Pt(0)
runs(b.paragraphs[0], "**Abstract**", 9)
P("TabTransformer models for diabetes prediction are normally evaluated on complete records, but laboratory results are "
  "often missing in practice. Using the 100,000-record public dataset of an earlier TabTransformer study, we examine what "
  "happens when glycaemic tests are absent. A conventionally trained TabTransformer falls from "
  f"{pc(A0.loc['clean', 'accuracy'])} accuracy to {pc(A0.loc['drop_hba1c', 'accuracy'])} when HbA1c is missing, because "
  "median imputation inserts a value above the diagnostic cutoff. Training with simulated missingness raises this to "
  f"{pc(C.loc[('drop_hba1c', 'A4'), 'accuracy_mean'])}. Matched controls, including a tabular foundation model, show that "
  "the gain comes from the training recipe and not from attention. We add a conformal triage layer that calibrates "
  "thresholds for each pattern of missing inputs, decides or recommends the next test, and divides the error budget across "
  f"sequential tests ({pc(u10.coverage)} coverage at a 90% target with {u10.mean_tests_ordered:.2f} tests per patient instead "
  "of three). Three further contributions are new. *Decision intervals* state which result of the recommended test would "
  f"settle a deferred case; the learned cut-offs for HbA1c ({di_f.high_cut_median:.2f}%) and fasting glucose "
  f"({di_h.high_cut_median:.0f} mg/dL) coincide with the ADA thresholds. When clinicians rather than chance choose the tests, "
  f"calibration that imposes each pattern on all patients covers only {pc(im_f['imposed'].coverage_1)} of diabetic patients "
  "who arrive with fasting glucose alone; weighting calibration records by the ordering propensity, estimated without labels, "
  f"restores {pc(im_f['weighted'].coverage_1)}. On {NCO['n']:,.0f} adults from NHANES 2011–2016, where the 2-h glucose test "
  f"is missing for {pc(1 - NCO['ogtt_present_y1'], 0)} of those with diabetes, the Kaggle-trained model reaches ROC-AUC "
  f"{ND.loc[('real', 'A4_transfer'), 'roc_auc']:.3f} without retraining. For a model trained on NHANES, calibration that "
  f"ignores the pattern covers {pc(nh_marg.coverage_0)} of non-diabetic adults without that test, and pattern-conditional "
  f"calibration {pc(nh_real.coverage_0)}. Coverage did not differ by sex or ethnicity beyond chance on the Kaggle data, but "
  f"ranged from {pc(ng_min)} to {pc(ng_max)} across NHANES groups. High-risk decisions are reliable; "
  "low-risk decisions are not. The system is released as a Docker Compose application with an automated build workflow.",
  indent=False, size=9.5, container=b)

# ------------------------------------------------------------------ 1
H1("1. Introduction")
P("Diabetes mellitus affected an estimated 537 million adults in 2021, and prevalence is projected to rise [1]. Machine "
  "learning models trained on routine clinical variables are widely proposed for earlier detection. Al Khaidar and Kurnia [2] "
  "applied TabTransformer [3], an architecture that uses self-attention over categorical features, to 100,000 patient "
  "profiles and reported 82.55% accuracy and a ROC-AUC of 0.9009.")
P("That study assumes that every input is available. In screening clinics it often is not: HbA1c may not have been ordered, "
  "or a fasting sample may not have been possible. A model deployed in that setting has to answer two questions that accuracy "
  "on complete records does not address. Can its output still be trusted when a test is missing? And if not, which test should "
  "be ordered next?")
P("This paper keeps the research problem, dataset and baseline model of [2] and studies those two questions. It also takes up "
  "items that recent diabetes-prediction studies list as future work: foundation models and counterfactual explanations [4], "
  "external validation and auditing for subgroup bias [6], and validation on real clinical data [7], [8]. Its contributions "
  "are:")
LIST("List Number", (
    "**A controlled account of robustness to missing tests.** We show why the baseline fails when HbA1c is absent, and use "
    "matched controls, including the tabular foundation model TabPFN [19], to separate the effect of the training recipe from "
    "that of the architecture.",
    "**Missingness-conditional conformal triage.** Each pattern of missing inputs receives its own class-specific thresholds, "
    "so that the stated coverage holds for that pattern and not only on average. Undecided records receive a recommendation "
    "for the next test.",
    "**A correction for sequential testing.** We show that following such recommendations step by step breaks the coverage "
    "guarantee, and restore it by splitting the error budget across stages.",
    "**Decision intervals for the missing test.** For an undecided record, the system reports which values of the recommended "
    "test would lead to each decision, so that the recommendation can be explained and checked against clinical cut-offs.",
    "**Coverage when clinicians choose the tests.** We show that pattern-specific calibration fails when tests are ordered "
    "because of earlier results, and repair it with weights estimated from records of which tests were ordered, without labels.",
    "**External validation with real missing tests.** On NHANES 2011–2016 the Kaggle-trained model is applied without "
    "retraining, missing tests follow the survey’s real protocol, and coverage is audited by sex and ethnicity.",
    "**A reproducible deployment.** The evaluated model is served by the same inference code that produced the results, in "
    "containers with an automated build and test workflow."))

# ------------------------------------------------------------------ 2
H1("2. State of the Art")
H2("2.1. Tabular models for diabetes prediction")
P("TabTransformer embeds each categorical feature, passes the embeddings through Transformer encoder layers, concatenates the "
  "result with the numerical features and classifies with a multilayer perceptron (MLP) [3]. It was applied to the present "
  "dataset in [2] and to Internet-of-Things data with post-hoc explanations in [4]. Other recent work improves feature "
  "selection, through adaptive ensembles [5] or consensus voting [6], or adds calibration and explanation to classical models "
  "[7], [8]. On general tabular benchmarks, tree ensembles remain a strong reference that deep models often do not exceed "
  "[9], which is why we include one here.")
H2("2.2. Missing values and uncertainty")
P("For prediction, imputation followed by a sufficiently flexible learner can be optimal for almost any imputation function, "
  "provided that the learner is trained on imputed data [10]. Post-hoc calibration such as temperature scaling aligns "
  "probabilities with outcomes [11], but only for data that resemble the calibration set. Conformal prediction gives "
  "finite-sample coverage guarantees for any model, provided that calibration and test data are exchangeable [12], [13]. "
  "Zaffran *et al.* [14] showed that its coverage can differ greatly between missingness patterns and proposed calibrating on "
  "data masked in the same way as the test record. Our calibration step applies that principle to binary classification with "
  "class-specific thresholds.")
H2("2.3. Choosing the next test")
P("Active feature acquisition studies which feature to measure next for a given instance [15]. Conformal set size has been "
  "used to decide when more data are needed [16], and reinforcement learning has been used to learn acquisition policies [17]. "
  "We are not aware of earlier work that combines pattern-specific conformal calibration with test ordering for diabetes, or "
  "that measures how ordering tests until the answer is decisive affects coverage in this setting. The individual components "
  "are established; the contribution is their combination, the correction for sequential use, and the controlled evaluation.")
H2("2.4. Informative missingness, explanations, fairness and external data")
P("Coverage that holds for every missingness pattern cannot be obtained without assumptions on the data [20]. Recent methods "
  "achieve it when values are missing at random or not at random [21], or adjust for fairness across groups with incomplete "
  "covariates [22]. A related tool, weighted conformal prediction, keeps coverage when the covariate distribution differs "
  "between calibration and test data, using weights proportional to the density ratio [23]. These methods were evaluated on "
  "general benchmarks with one prediction per record, not on sequential test ordering.")
P("Counterfactual explanations state how inputs would have to change for a prediction to change [24], and algorithmic recourse "
  "has been extended to inputs with missing values [25]. Both explain the decision for the values that were measured. We "
  "instead explain a *missing* value: which result of the unmeasured test would settle the case. Equalised coverage requires "
  "conformal sets to cover each demographic group at the stated level [26]. Diabetes models have been built on the US National "
  "Health and Nutrition Examination Survey (NHANES), with survey-weighted conformal sets [27] or for three classes [28], but on "
  "complete records. Table 1 summarises what is taken from earlier work and what is added here.")
TABLE("Table 1. Position relative to earlier work", ["Topic", "Previously done", "Added in this paper"],
      [["TabTransformer on this dataset", "Accuracy on complete records [2]",
        "Failure without HbA1c explained; controls show attention is not needed"],
       ["Conformal sets with missing inputs", "Pattern-wise calibration, general benchmarks [14], [20]–[22]",
        "Class-wise triage that recommends the next test; correction for sequential testing"],
       ["Informative missingness", "Weighted and mask-conditional methods [21]–[23]",
        "Simulated clinician ordering; weights from order logs without labels; sequential evaluation"],
       ["Explanations", "Counterfactuals and recourse for measured inputs [24], [25]",
        "Value intervals of the missing test that would decide the case"],
       ["Fairness", "Equalised coverage [26]; fair sets with incomplete covariates [22]",
        "Coverage by sex and ethnicity for every missingness pattern, on two datasets"],
       ["Foundation models", "TabPFN handles missing values natively [19]", "Compared with A4 on missing diabetes tests"],
       ["NHANES diabetes models", "Complete records [27], [28]",
        "External validation of a model trained on other data, with the survey’s real missing tests"]],
      [3.6, 5.6, 7.6], left_cols=(0, 1, 2))

# ------------------------------------------------------------------ 3
H1("3. Method")
FIG("fig1_pipeline.png", "Figure 1. Triage with an incomplete record. Thresholds depend on which inputs are missing; "
    "undecided records return with one more test.")
H2("3.1. Dataset")
P("We use the public Kaggle dataset of [2]: 100,000 records with 31 columns, no missing values and a diabetes prevalence of "
  "60.0%. The target is *diagnosed_diabetes*. Two columns are excluded because they leak the target: *diabetes_stage* and "
  "*diabetes_risk_score*.")
P("An audit indicates that the data are at least partly synthetic. Every record with HbA1c ≥ 6.5% or fasting glucose ≥ 126 "
  "mg/dL, which are cutoffs of the American Diabetes Association (ADA) [18], is labelled diabetic. Adding postprandial glucose "
  "≥ 200 mg/dL gives a simple rule that agrees with 92.11% of all labels. Nearly all remaining errors are patients labelled "
  "diabetic although all three values are below the cutoffs; they make up 16.5% of the below-cutoff group. This structure "
  "limits what any model can achieve, and we return to it when interpreting the results.")
H2("3.2. Data splits")
P("Each run divides the data into 70% training, 15% validation and 15% test sets (69,999, 15,001 and 15,000 records), "
  "stratified by the target. Experiments are repeated with three seeds (42, 101, 202), each of which draws a new split as well "
  "as a new initialisation. Scaling, imputation values, feature selection and the ordering policy are fitted on training data; "
  "calibration and thresholds on validation data. Test data are used only for the reported results.")
H2("3.3. Models and controls")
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
H2("3.4. Missingness-conditional conformal sets")
P("Let *z*(*x*, *m*) be the logit for a record *x* with missingness pattern *m*. For each pattern, we apply *m* to every "
  "validation record and compute one threshold per class. With *n*₁ diabetic and *n*₀ non-diabetic validation records and error "
  "level α:")
EQ("*t*₁(*m*) = the ⌈(*n*₁ + 1)(1 − α)⌉-th largest logit among diabetic records,")
EQ("*t*₀(*m*) = the ⌈(*n*₀ + 1)(1 − α)⌉-th smallest logit among non-diabetic records.")
P("The prediction set contains “diabetic” if *z* ≥ *t*₁(*m*) and “non-diabetic” if *z* ≤ *t*₀(*m*). If calibration and test "
  "records are exchangeable and missingness does not depend on the patient, the true label is in the set with probability at "
  "least 1 − α within each class and for each pattern. A set with one label is a decision; a set with both labels defers. "
  "Because thresholds act on the ranking of logits, they are unaffected by temperature scaling. With eight inputs there are 256 "
  "patterns, and all thresholds are computed in advance. The comparison method, *complete-record calibration*, uses the "
  "thresholds for complete records everywhere.")
H2("3.5. Recommending the next test")
P("For a deferred record, we recommend the missing glycaemic test with the highest *resolution rate*: the share of deferred "
  "training records with the same pattern that become decided once that test is added. The record is then re-evaluated, for at "
  "most *K* = 4 assessments (no tests, then one, two and three).")
P("This creates a problem. Each assessment is valid on its own, but the procedure stops at the first one that looks decisive, "
  "so errors accumulate. We compare two corrections. The *union bound* runs each stage at level α/*K*. For a testing order fixed "
  "in advance, the final set is one of *K* sets, so")
EQ("P(true label not in the final set) ≤ Σₖ P(true label missed at stage *k*) ≤ *K* · α/*K* = α,")
P("which restores the guarantee. The *tuned* variant chooses the largest per-stage level that reaches the target on a held-out "
  "half of the validation set. It is less conservative but has no formal guarantee.", indent=False)
H2("3.6. Decision intervals for the missing test")
P("For a deferred record we scan the recommended test *j* over its valid range, in steps of 0.05% for HbA1c and 1 mg/dL for "
  "glucose, with all other inputs as entered and other missing tests still missing. Each value *v* gives a logit "
  "*z*(*x*, *x*ⱼ = *v*) and the thresholds of the pattern the record will have once *j* is measured. The result is a list of "
  "value intervals labelled “low risk”, “still undecided” or “diabetes likely”. Because the intervals are computed with "
  "the same network and thresholds that will be applied after the test, they inherit the coverage guarantee and contain no "
  "approximation beyond the grid step. The API returns them with every recommendation, and the service uses the stage level "
  "α/*K* of Section 3.5.")
H2("3.7. Tests ordered by clinicians")
P("The calibration in Section 3.4 imposes each pattern on every validation record. This assumes that patients who arrive with "
  "a given pattern resemble all other patients. In practice, HbA1c is often ordered *because* fasting glucose was high. We "
  "simulate such ordering separately on each split. Fasting glucose is measured with probability σ(1 + 0.5 *z*_age + 0.5 "
  "*z*_BMI), where σ is the logistic function and *z* a standardised value. HbA1c is ordered with probability "
  "σ(−1.5 + 0.15 (FPG − 105)) if fasting glucose (FPG) is known and σ(−0.5 + 0.8 family history + 0.5 *z*_BMI) otherwise. "
  "Postprandial glucose is ordered with probability 0.5 if FPG is between 100 and 125 mg/dL and HbA1c is not already ≥ 6.5%, "
  "and 0.05 otherwise. Ordering depends only on observed values, so tests are missing at random but not completely at random.")
P("Within a pattern *m*, the patients then differ from the whole population only in their observed inputs, which is a "
  "covariate shift. Following [23], each validation record *i* receives the weight π̂ₘ(*xᵢ*), an estimate of the probability "
  "of arriving with pattern *m* given the inputs observed under *m*. The estimate comes from a gradient-boosting classifier "
  "trained on the training split’s ordering records, which need no diagnosis. For a test record *x*, the threshold for class 0 "
  "becomes")
EQ("*t*₀(*x*; *m*) = min { *s* : Σ_{*i*: *yᵢ* = 0, *zᵢ* ≤ *s*} π̂ₘ(*xᵢ*) ≥ (1 − α) [ Σ_{*i*: *yᵢ* = 0} π̂ₘ(*xᵢ*) + π̂ₘ(*x*) ] },")
P("and analogously for class 1. With equal weights it reduces to Section 3.4. We compare this *weighted* calibration with "
  "*imposed* calibration (Section 3.4) and with an *oracle* that calibrates only on validation patients who really arrived with "
  "pattern *m*, which would require labelled data from the clinic. Each method is evaluated at arrival and along the full "
  "sequential path with the union bound.", indent=False)
H2("3.8. External validation on NHANES")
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
  f"Section 4.3. Because the cohort is small, results are averaged over {N_SPLITS} random 50/25/25 splits. Survey weights are "
  "not used, so the numbers describe the sample, not the US population.")
H2("3.9. Coverage by sex and ethnicity")
P("Neither sex nor ethnicity is a model input, so pattern-specific sets promise coverage only on average over groups. For "
  "every missingness pattern, class and group, we compare test coverage with the target using a one-sided binomial test and "
  "control the false discovery rate with the Benjamini–Hochberg procedure. We also calibrate separately per group, as "
  "equalised coverage proposes [26]. The audit is repeated on NHANES, which records sex and ethnicity as self-reported.")
H2("3.10. Evaluation")
P("We measure accuracy and ROC-AUC under random missingness (10–30%), removal of specific tests, and Gaussian noise, and compare "
  "paired predictions with McNemar’s test. For triage we report coverage (the share of patients whose true label is in the final "
  "set), the decided rate, the mean number of tests ordered, and the share of high-risk and low-risk decisions that are correct. "
  f"Values are means over three seeds, or over {N_SPLITS} splits for NHANES, unless stated otherwise.")

# ------------------------------------------------------------------ 4
H1("4. Results and Discussion")
H2("4.1. Reproduction of the baseline")
a42 = rd("multiseed_a0_vs_a4_per_seed.csv").query("model=='A0_Baseline_Uncal' and scenario=='clean' and seed==42").iloc[0]
KEYS = ("accuracy", "roc_auc", "precision_1", "recall_1", "f1_1")
TABLE("Table 2. Baseline TabTransformer on complete records",
      ["Source", "Accuracy", "ROC-AUC", "Precision", "Recall", "F1-score"],
      [["Reported in [2]", "0.8255", "0.9009", "0.8637", "0.8420", "0.8527"],
       ["Our reproduction, A0 (seed 42)"] + [f"{a42[k]:.4f}" for k in KEYS],
       ["Our reproduction, A0 (three seeds)"] + [f"{A0.loc['clean', k]:.4f}" for k in KEYS],
       ["ADA rule, no learning", f"{C.loc[('clean', 'ADA_rule'), 'accuracy_mean']:.4f}", "–", "–",
        f"{C.loc[('clean', 'ADA_rule'), 'recall_1_mean']:.4f}", "–"]],
      [5.6, 2.1, 2.1, 2.1, 2.1, 2.1], "Precision, recall and F1-score are for the diabetic class.")
P("Our reproduction is more accurate than the published result (Table 2). The original article does not state its split, batch "
  "size, number of epochs or seed, so we cannot identify the cause and do not claim the difference as an improvement. The more "
  f"useful comparison is with the ADA rule, which reaches {acc('clean', 'ADA_rule')} without any training. On complete records "
  "of this dataset, learned models mainly rediscover the diagnostic cutoffs. Their possible value lies in records where those "
  "measurements are missing.")

H2("4.2. What makes the model robust")
P(f"When HbA1c is removed, A0 drops to {pc(A0.loc['drop_hba1c', 'accuracy'], 2)}, about the share of diabetic patients in the "
  "data. The median HbA1c is 6.52%, just above the 6.5% cutoff, so imputing it makes nearly every patient look diabetic. "
  f"HGB-clean also falls to {acc('drop_hba1c', 'HGB_clean')}: it accepts missing values natively but never saw any during "
  f"training. A4 retains {acc('drop_hba1c', 'A4')} (Figure 2).")
FIG("fig2_controls.png", "Figure 2. Accuracy under corruption. Orange: trained on complete records. Blue: trained with simulated "
    "missingness and noise.", 12.5)
ROWS = [("clean", "No corruption"), ("mcar_20", "20% missing at random"), ("drop_hba1c", "HbA1c missing"),
        ("drop_glucose_and_hba1c", "HbA1c + fasting missing"), ("noise_0.25", "Noise, 0.25 SD"),
        ("mcar_20_noise_0.25", "20% missing + noise")]
rows = []
for s, n in ROWS:
    v = [A0.loc[s, "accuracy"]] + [C.loc[(s, m), "accuracy_mean"]
                                   for m in ("A4", "MLP_aug", "HGB_aug", "LR_aug", "HGB_clean", "ADA_rule")]
    best = max(f"{100 * x:.2f}" for x in v)
    rows.append([n] + [f"**{100 * x:.2f}**" if f"{100 * x:.2f}" == best else f"{100 * x:.2f}" for x in v])
TABLE("Table 3. Test accuracy (%) of the models and controls, mean of three seeds",
      ["Scenario", "A0", "A4", "MLP-aug", "HGB-aug", "LR-aug", "HGB-clean", "ADA rule"], rows,
      [4.4, 1.6, 1.6, 1.9, 1.9, 1.7, 2.1, 1.8],
      "Bold marks the highest value in each row. A0 uses nine features; the other models use the consensus features.")
P(f"The controls show that the Transformer is not responsible for this robustness (Table 3). MLP-aug stays within "
  f"{100 * gap_mlp:.2f} percentage points of A4’s mean accuracy and within {gap_auc:.4f} of its ROC-AUC in all {len(SCEN)} "
  f"scenarios tested. Of {len(mcn)} McNemar tests between the two, {n_sig} give *p* < 0.05, and "
  f"{n_bonf} remains significant after Bonferroni correction, so any difference is small. HGB-aug matches A4 when "
  "specific tests are missing, is slightly better on complete and randomly incomplete records, and is slightly worse under noise.")
P("There is a structural reason. Feature selection leaves A4 with a single categorical input, family history. Self-attention "
  "over one token has nothing to relate it to, so the encoder, which holds "
  f"{100 * enc['encoder_params'] / enc['total_params']:.0f}% of the model’s parameters, reduces to a lookup table with three rows "
  "(no, yes, missing). Replacing it with such a table changes no test logit by more than 10⁻⁵. The practical conclusion is that "
  "the training recipe should be adopted, and that the choice of architecture is secondary.")
rows = []
for s_, n_ in ROWS:
    v = [TPm.loc[(s_, m), "accuracy"] for m in ("A4", "HGB_aug", "TabPFN_clean", "TabPFN_aug")]
    best = max(f"{100 * x:.2f}" for x in v)
    rows.append([n_] + [f"**{100 * x:.2f}**" if f"{100 * x:.2f}" == best else f"{100 * x:.2f}" for x in v])
TABLE(f"Table 4. Paired comparison with TabPFN on {TP.n_test.iloc[0]:,} test patients per seed, accuracy (%)",
      ["Scenario", "A4", "HGB-aug", "TabPFN-clean", "TabPFN-aug"], rows, [5.0, 2.2, 2.2, 2.6, 2.6],
      "Bold marks the highest value in each row. TabPFN receives 3,000 training records as context.")
tp_aug = TP[TP.model == "TabPFN_aug"]
tp_cl = TP[TP.model == "TabPFN_clean"]
tp_sig = int((tp_aug.mcnemar_p_vs_A4 < 0.05 / len(tp_aug)).sum())
tp_gap = (TPm.xs("TabPFN_aug", level="model").accuracy - TPm.xs("A4", level="model").accuracy).abs().max()
P("A pretrained foundation model leads to the same conclusion (Table 4). Given complete records as context, TabPFN accepts "
  "missing values natively, yet without HbA1c it collapses like A0: "
  f"{pc(TPm.loc[('drop_hba1c', 'TabPFN_clean'), 'accuracy'], 2)} accuracy and ROC-AUC "
  f"{TPm.loc[('drop_hba1c', 'TabPFN_clean'), 'roc_auc']:.2f}, against {pc(TPm.loc[('drop_hba1c', 'A4'), 'accuracy'], 2)} "
  "for A4. Accepting a missing value is not the same as having seen records without it. Given the corrupted records as "
  "context, it is within "
  f"{100 * tp_gap:.2f} percentage points of A4 in every scenario, and {tp_sig} of {len(tp_aug)} McNemar tests remain "
  "significant after Bonferroni correction. What the model is shown during training matters more than which model it is.")

H2("4.3. Coverage when tests are missing")
P("Calibrating on complete records is adequate only while HbA1c is present (Figure 3). Without HbA1c, coverage for patients "
  f"without diabetes falls to {pc(hb.loc[CC, 'coverage_0'])}, and with all three glycaemic tests missing to "
  f"{pc(all3.loc[CC, 'coverage_0'])}: almost everyone is confidently labelled diabetic. Coverage for patients with diabetes rises "
  "at the same time, so the average understates the failure. Pattern-specific calibration brings both classes to between "
  f"{pc(pcal.min())} and {pc(pcal.max())} for every combination.")
FIG("fig3_coverage.png", "Figure 3. Coverage by class at a 95% target for each combination of missing glycaemic tests (model A4).",
    15.5)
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

H2("4.4. Ordering tests one at a time")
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
TABLE("Table 5. Sequential test ordering, starting with no glycaemic test",
      ["Procedure", "Coverage", "Decided", "Tests per patient", "High-risk calls correct", "Low-risk calls correct"], rows,
      [4.8, 2.0, 2.0, 2.4, 2.8, 2.8])
P(f"Without correction, stopping at the first decisive answer reduces coverage to {pc(n10.coverage)} at the 90% target and to "
  f"{pc(n05.coverage)} at the 95% target (Table 5, Figure 4). The error rate is then {(1 - n10.coverage) / 0.10:.1f} and "
  f"{(1 - n05.coverage) / 0.05:.1f} times the stated one. The union bound restores coverage to {pc(u10.coverage)} and "
  f"{pc(u05.coverage)}, with {u10.mean_tests_ordered:.2f} and {u05.mean_tests_ordered:.2f} tests per patient instead of three. It "
  f"is conservative: the tuned variant reaches {pc(t10.coverage)} at the 90% target with {t10.mean_tests_ordered:.2f} tests and "
  "decides more patients, but without a guarantee. Ordering every test decides more patients than either correction, so the "
  "saving in tests has a price in deferrals.")
FIG("fig4_sequential.png", "Figure 4. Coverage against the number of tests ordered. Dashed lines mark the target.", 15.0)
P("Coverage should not be read as the probability that a decision is correct. With the union bound at the 90% target, "
  f"{pc(u10.ppv)} of high-risk decisions are correct but only {pc(u10.npv)} of low-risk decisions, and only "
  f"{pc(u10.ruled_out_0)} of patients without diabetes receive a low-risk decision at all. The reason is the group described in "
  "Section 3.1, whose glycaemic values look normal although they are labelled diabetic. On these data, the method can support "
  "ruling diabetes in, but it cannot safely rule it out.")

H2("4.5. Explaining a deferral")
P("Decision intervals show what the recommended test can and cannot achieve (Figure 5, Table 6). For deferred patients whose "
  "next test is HbA1c, the lowest value that gives “diabetes likely” has a median of "
  f"{di_f.high_cut_median:.2f}% (5th–95th percentile {di_f.high_cut_p05:.2f}–{di_f.high_cut_p95:.2f}%). When fasting glucose "
  f"is the missing test, the median is {di_h.high_cut_median:.0f} mg/dL. Neither value was given to the model; both coincide "
  "with the ADA thresholds of 6.5% and 126 mg/dL [18]. For postprandial glucose the median is "
  f"{di_b.high_cut_median:.0f} mg/dL, above the ADA value of 200, and the spread is wide.")
FIG("fig6_intervals.png", "Figure 5. Decision intervals at a 90% target (seed 42). Left and centre: the lowest value of the "
    "missing test that gives “diabetes likely”, per deferred patient. Right: where the true value of the test falls, mean of "
    "three seeds.", 16.0)
rows = []
for k, n_ in (("no_labs", "No glycaemic test → HbA1c"), ("fasting_only", "Fasting glucose → HbA1c"),
              ("hba1c_only", "HbA1c → fasting glucose"), ("hba1c_fasting", "HbA1c + fasting → postprandial")):
    d_ = DI.loc[(0.10, k)]
    rows.append([n_, pc(d_.deferred_rate, 0), pc(d_.has_low_region, 0), pc(d_.land_low), pc(d_.land_gap), pc(d_.land_high),
                 pc(d_.ppv_if_high), pc(d_.npv_if_low)])
TABLE("Table 6. Decision intervals at a 90% target, mean of three seeds",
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

H2("4.6. When clinicians choose the tests")
P("Under clinician ordering, imposed calibration fails in the clinically dangerous direction (Figure 6). Patients who arrive "
  "with fasting glucose alone are mostly those whose glucose looked normal, so the diabetic patients among them look healthier "
  f"than diabetic patients in general. Imposed calibration covers {pc(im_f['imposed'].coverage_1)} of them at a 90% target: "
  "for about one in four, “diabetic” is excluded from the set. Patients who arrive with all three tests were selected for borderline values, and "
  f"coverage falls to {pc(im_a['imposed'].coverage_0)} and {pc(im_a['imposed'].coverage_1)} for the two classes. Across "
  "patterns with at least 50 patients of each class, the worst class-wise coverage averages "
  f"{pc(IMW[(0.10, 'entry_only', 'imposed')])} with imposed calibration, {pc(IMW[(0.10, 'entry_only', 'weighted')])} with "
  f"weighting and {pc(IMW[(0.10, 'entry_only', 'oracle')])} with the oracle.")
FIG("fig7_informative.png", "Figure 6. Coverage at arrival when tests are ordered by simulated clinicians, 90% target, mean "
    "of three seeds. Rare patterns (below 1% of patients) are omitted.", 15.5)
P(f"Weighting restores {pc(im_f['weighted'].coverage_1)} for diabetic patients arriving with fasting glucose alone, close to "
  f"the oracle’s {pc(im_f['oracle'].coverage_1)}, without labelled data from the clinic. The price is fewer decisions: "
  f"{pc(im_f['weighted'].decided_rate)} of these patients are decided instead of {pc(im_f['imposed'].decided_rate)}. Along the "
  "full sequential path with the union bound, weighting gives "
  f"{pc(im_s['weighted'].coverage_1)} coverage of diabetic patients against {pc(im_s['imposed'].coverage_1)} without it, "
  f"with {im_s['weighted'].mean_tests_ordered:.2f} rather than {im_s['imposed'].mean_tests_ordered:.2f} extra tests. The "
  "guarantee requires that the ordering depends only on recorded values and that the propensity model is accurate; ordering "
  "based on unrecorded suspicion would break it.")

H2("4.7. External validation on NHANES")
SCN = (("real", "As recorded"), ("drop_hba1c", "HbA1c removed"), ("drop_fasting", "Fasting glucose removed"),
       ("drop_hba1c_fasting", "Both removed"), ("drop_all_labs", "No glycaemic test"))
rows = []
for k, n_ in SCN:
    rows.append([n_, f"{ND.loc[(k, 'A4_transfer'), 'roc_auc']:.3f}", f"{ND.loc[(k, 'HGB_aug'), 'roc_auc']:.3f}",
                 pc(ND.loc[(k, 'ADA_rule'), 'accuracy']),
                 pc(nworst(k, "A4_transfer", "kaggle")), pc(nworst(k, "HGB_aug", "marginal")),
                 pc(nworst(k, "HGB_aug", "imposed")), pc(nworst(k, "HGB_aug", "real"))])
TABLE(f"Table 7. NHANES 2011–2016 (n = {NCO['n']:,.0f}), mean of {N_SPLITS} splits",
      ["Glycaemic tests", "AUC A4-transfer", "AUC HGB-NHANES", "ADA rule accuracy", "Kaggle thresholds",
       "Marginal", "Imposed", "Pattern"], rows, [3.4, 1.9, 1.9, 1.9, 2.0, 1.8, 1.8, 1.8],
      "The last four columns give the lowest class-wise coverage over the two real OGTT patterns at a 90% target: “Kaggle "
      "thresholds” for A4-transfer, the others for HGB-NHANES. The OGTT is missing as recorded in every row.")
P(f"The Kaggle-trained network ranks NHANES patients well (Table 7): ROC-AUC {ND.loc[('real', 'A4_transfer'), 'roc_auc']:.3f} "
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
P("The real OGTT pattern reproduces the problem of Section 4.6 with real data. Because most NHANES adults without an OGTT "
  "have diabetes, the model trained on NHANES learned that a missing OGTT signals diabetes, and non-diabetic adults without "
  "one receive higher scores than other non-diabetic adults. Calibrating once over all records therefore covers only "
  f"{pc(nh_marg.coverage_0)} of them. Calibrating within the real pattern gives {pc(nh_real.coverage_0)}, and imposed "
  f"calibration {pc(nh_imp.coverage_0)}, because masking the OGTT raises every validation record’s score in the same way. "
  "The Kaggle-trained network never saw this association and is less affected "
  f"({pc(nh_a4m.coverage_0)} with marginal calibration). Missingness that carries information helps prediction, but "
  "calibration must then condition on it.")

H2("4.8. Coverage by sex and ethnicity")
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

H2("4.9. Reproducibility and deployment")
TABLE("Table 8. Software architecture", ["Component", "Technology", "Role"],
      [["Frontend", "Angular 22, nginx 1.29", "Dashboard on port 4200; calls the API over HTTP with JSON"],
       ["Backend", "Flask 3.1.3, Python 3.12, gunicorn",
        "Port 5000: /api/predict (original classifiers), /api/triage and the triage page (this work)"],
       ["Orchestration", "Docker Compose", "Builds both images; starts the frontend once the backend is healthy"],
       ["Continuous integration", "GitHub Actions",
        "On a push or pull request to main: triage tests, image builds, start-up and three HTTP checks"]],
      [3.6, 5.0, 8.2], left_cols=(0, 1, 2))
P("The code is in the repository https://github.com/231969-max/model-training-diabeties-ds-, and the system is started with "
  "*docker compose up --build* (Table 8). Because the encoder reduces to a lookup table, the triage service needs only NumPy and "
  "a JSON file with weights and thresholds, and the experiments use the same inference module as the service. The backend build "
  "context is an allow-list, so datasets, checkpoints and other local files do not enter the image. Library versions are fixed to "
  "those with which the stored classifiers were verified to load.")
FIG("fig5_triage_screenshot.png", "Figure 7. Triage page served by the backend container. HbA1c and postprandial glucose are not "
    "measured, so the system defers, recommends HbA1c and lists which HbA1c results would decide the case.", 11.5)
P("We verified the system locally. Both images built, both containers reported a healthy state, the triage and Angular unit tests "
  "passed, and a browser session confirmed requests from the Angular page to Flask and the triage page in Figure 7. "
  "[[After pushing, add the GitHub Actions run link and its result here.]]")
P("Two integration problems were found. First, the dashboard received the Flask response but continued to display a built-in "
  "browser estimate, because Angular’s zoneless change detection does not react to ordinary fields changed in a callback. The "
  "fields are now signals, and a regression test covers the case. Second, the backend replaces its trained classifiers with a "
  "hand-written formula if the model files fail to load. The health check now reports this and marks the container unhealthy.")
P("These checks show that the configured images build, start and answer requests. They are not evidence of model accuracy, "
  "production readiness or public deployment.")

H2("4.10. Limitations")
LIST("List Bullet", (
    "**Data.** The development dataset is at least partly synthetic and its labels largely follow diagnostic cutoffs. NHANES "
    "provides real records, but it is a cross-sectional survey, not a clinic, and survey weights were not used.",
    "**Missingness.** Clinician ordering was simulated, and the weighted correction assumes that ordering depends only on "
    "recorded values. In NHANES the missing OGTT is real, but HbA1c and fasting glucose were removed by us.",
    "**Noise.** Conformal coverage was evaluated under missingness but not under measurement noise.",
    "**Scope.** TabPFN was evaluated on a subsample with the v2 weights, the NHANES groups are small, and the number of tests is "
    "the only cost considered. The ordering may change with other populations or prices.",
    "**Circularity.** HbA1c and glucose define the diagnosis. Results with all tests available describe agreement with a "
    "diagnostic rule and not early prediction."))

# ------------------------------------------------------------------ 5
H1("5. Conclusions")
P("A TabTransformer trained on complete records is unsafe when HbA1c is missing: its accuracy falls to "
  f"{pc(A0.loc['drop_hba1c', 'accuracy'])}. Training with simulated missingness largely repairs this, and it does so equally well "
  "without the Transformer. Accuracy alone does not tell a user when to trust a result from an incomplete record. Calibrating "
  "conformal thresholds for each missingness pattern does, and it turns undecided cases into a recommendation for the next test. "
  "When those recommendations are followed step by step, the error budget must be divided across the steps; otherwise the stated "
  "coverage is lost. With that correction, the system orders "
  f"{u10.mean_tests_ordered:.1f} of three tests on average at a 90% target and meets its coverage target, but on these data it is "
  "suitable only for ruling diabetes in. For an undecided record, it can also state which result of the next test would decide "
  "the case, and the cut-offs it learned agree with the ADA thresholds. Two conditions matter in practice. When clinicians "
  "choose the tests, calibration must account for who receives which test; weighting by the ordering propensity does so without "
  "labels. And a model trained on one population can transfer to another, as the NHANES results show, but its thresholds must "
  "be recalibrated on local records with their real missingness patterns. Future work should evaluate the method in a clinic, "
  "with test ordering recorded as it happens and the actual cost of each test.")

H1("References")
refs = [
    "H. Sun *et al.*, “IDF Diabetes Atlas: Global, regional and country-level diabetes prevalence estimates for 2021 and "
    "projections for 2045,” *Diabetes Res. Clin. Pract.*, vol. 183, p. 109119, 2022, doi: 10.1016/j.diabres.2021.109119.",
    "Al Khaidar and S. Kurnia, “Classification of health indicators for diabetes mellitus prediction using a TabTransformer model "
    "on clinical tabular data,” *J. Comput. Sci. Res. (JoCoSiR)*, vol. 2, no. 2, pp. 9–15, doi: 10.65126/jocosir.v2i2.52.",
    "X. Huang, A. Khetan, M. Cvitkovic, and Z. Karnin, “TabTransformer: Tabular data modeling using contextual embeddings,” "
    "arXiv:2012.06678, 2020.",
    "S. Mukherjee and D. De, “XAI-IoT based real-time diabetes prediction using TabTransformer,” *Med. Novel Technol. Devices*, "
    "vol. 30, p. 100435, 2026, doi: 10.1016/j.medntd.2026.100435.",
    "K. Natarajan, D. Baskaran, and S. Kamalanathan, “An adaptive ensemble feature selection technique for model-agnostic diabetes "
    "prediction,” *Sci. Rep.*, vol. 15, p. 6907, 2025, doi: 10.1038/s41598-025-91282-8.",
    "J. Chen *et al.*, “A hybrid ensemble approach for diabetes prediction using consensus-based feature selection,” *Digit. "
    "Health*, vol. 12, 2026, doi: 10.1177/20552076261453207.",
    "D. Rossi *et al.*, “D.R.E.A.M: diabetes risk via explainable AI modeling,” *Multimed. Tools Appl.*, vol. 85, no. 2, p. 145, "
    "2026, doi: 10.1007/s11042-026-21240-7.",
    "T. F. Khan *et al.*, “A comparative and interpretable machine learning framework for reliable diabetes risk prediction,” "
    "*Sci. Rep.*, vol. 16, p. 31218, 2026, doi: 10.1038/s41598-026-61038-z.",
    "L. Grinsztajn, E. Oyallon, and G. Varoquaux, “Why do tree-based models still outperform deep learning on typical tabular "
    "data?,” in *Adv. Neural Inf. Process. Syst.*, 2022, arXiv:2207.08815.",
    "M. Le Morvan, J. Josse, E. Scornet, and G. Varoquaux, “What’s a good imputation to predict with missing values?,” in *Adv. "
    "Neural Inf. Process. Syst.*, 2021, arXiv:2106.00311.",
    "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in *Proc. Int. Conf. Mach. "
    "Learn. (ICML)*, 2017, arXiv:1706.04599.",
    "V. Vovk, A. Gammerman, and G. Shafer, *Algorithmic Learning in a Random World*. New York, NY, USA: Springer, 2005, doi: "
    "10.1007/b106715.",
    "A. N. Angelopoulos and S. Bates, “Conformal prediction: A gentle introduction,” *Found. Trends Mach. Learn.*, vol. 16, no. 4, "
    "pp. 494–591, 2023, doi: 10.1561/2200000101.",
    "M. Zaffran, A. Dieuleveut, J. Josse, and Y. Romano, “Conformal prediction with missing values,” in *Proc. Int. Conf. Mach. "
    "Learn. (ICML)*, PMLR vol. 202, pp. 40578–40604, 2023.",
    "L. Aronsson, A. Rahbar, and M. Haghir Chehreghani, “A survey on active feature acquisition strategies,” arXiv:2502.11067, "
    "2025.",
    "A. Hoarau, B. Quost, S. Destercke, and W. Waegeman, “Reducing aleatoric and epistemic uncertainty through multi-modal data "
    "acquisition,” arXiv:2501.18268, 2025.",
    "G. Bernardino, A. Jonsson, P. Clarysse, and N. Duchateau, “Sampling-guided exploration of active feature selection policies,” "
    "arXiv:2603.15110, 2026.",
    "American Diabetes Association Professional Practice Committee, “2. Diagnosis and classification of diabetes: Standards of care "
    "in diabetes—2025,” *Diabetes Care*, vol. 48, suppl. 1, pp. S27–S49, 2025, doi: 10.2337/dc25-S002.",
    "N. Hollmann *et al.*, “Accurate predictions on small data with a tabular foundation model,” *Nature*, vol. 637, no. 8045, "
    "pp. 319–326, 2025, doi: 10.1038/s41586-024-08328-6.",
    "M. Zaffran, J. Josse, Y. Romano, and A. Dieuleveut, “Predictive uncertainty quantification with missing covariates,” "
    "arXiv:2405.15641, 2024.",
    "J. Fan, J. Park, T. P. T. Vo, and N. Brunel, “Mask-conditional conformal prediction: Valid uncertainty for all missing data "
    "mechanisms,” arXiv:2512.14221, 2025.",
    "J. Kong, Y. Liu, and G. Yang, “Fair conformal prediction for incomplete covariate data,” arXiv:2504.12582, 2025.",
    "R. J. Tibshirani, R. Foygel Barber, E. J. Candès, and A. Ramdas, “Conformal prediction under covariate shift,” in *Adv. "
    "Neural Inf. Process. Syst.*, 2019, arXiv:1904.06019.",
    "S. Wachter, B. Mittelstadt, and C. Russell, “Counterfactual explanations without opening the black box: Automated "
    "decisions and the GDPR,” *Harv. J. Law Technol.*, vol. 31, no. 2, 2018, arXiv:1711.00399.",
    "K. Kanamori, T. Takagi, K. Kobayashi, and Y. Ike, “Algorithmic recourse with missing values,” arXiv:2304.14606, 2023.",
    "Y. Romano, R. Foygel Barber, C. Sabatti, and E. Candès, “With malice toward none: Assessing uncertainty via equalized "
    "coverage,” *Harv. Data Sci. Rev.*, vol. 2, no. 2, 2020, doi: 10.1162/99608f92.03f00592.",
    "M. Matabuena, J. C. Vidal, R. Ghosal, and J.-P. Onnela, “Screening for diabetes mellitus in the U.S. population using "
    "neural network models and complex survey designs,” arXiv:2403.19752, 2024.",
    "A. Mujahid and A. Penkova, “Beyond binary classification: Multiclass machine learning for diabetes and prediabetes risk "
    "prediction using NHANES,” arXiv:2611.16756, 2026.",
    "Centers for Disease Control and Prevention, National Center for Health Statistics, “National Health and Nutrition "
    "Examination Survey data, 2011–2016.” [Online]. Available: https://wwwn.cdc.gov/nchs/nhanes/",
    "A. Menke, S. Casagrande, L. Geiss, and C. C. Cowie, “Prevalence of and trends in diabetes among adults in the United "
    "States, 1988–2012,” *JAMA*, vol. 314, no. 10, pp. 1021–1029, 2015, doi: 10.1001/jama.2015.10029.",
]
for i, t in enumerate(refs, 1):
    p = P(f"[{i}]\t{t}", indent=False, align=LEFT, size=9)
    f = p.paragraph_format
    f.left_indent, f.first_line_indent, f.space_after = Cm(0.9), Cm(-0.9), Pt(2)
    f.tab_stops.add_tab_stop(Cm(0.9))
doc.save(os.path.join(HERE, "Conformal_Triage_Diabetes_Paper.docx"))
