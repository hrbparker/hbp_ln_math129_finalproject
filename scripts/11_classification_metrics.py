"""Phase 7: the standard classification metrics (accuracy, sensitivity, specificity, precision,
per-class F1, macro-F1, balanced accuracy, ROC-AUC, average precision) for our models and for
the preprint's Slovak confusion matrix.

    python3 scripts/11_classification_metrics.py          (about 1-2 minutes)
    EWA_N_REPEATS=1 python3 scripts/11_classification_metrics.py   (quick trial run)

Needs (all in cache/): speakers_clean.csv, splits.csv, task_features.csv, task_trill.npy

Definitions (class 1 = patient, class 0 = healthy; P = precision, R = recall)
  Accuracy           (TP+TN)/(TP+TN+FP+FN)          Sensitivity = recall of class 1 = TP/(TP+FN)
  Specificity        TN/(TN+FP) = recall of class 0  Precision = TP/(TP+FP)
  F1_k               2 P_k R_k / (P_k + R_k) for class k       Macro-F1 = (F1_0 + F1_1)/2
  Balanced accuracy  (sensitivity + specificity)/2
  ROC-AUC            Pr(s+ > s-) + 1/2 Pr(s+ = s-)             (threshold-free)
  Average precision  sum_j (R_j - R_{j-1}) P_j                 (threshold-free)

Protocol
  * L2 logistic regression (C = 0.01, balanced class weights), exactly as in scripts 05 and 08,
    with the same 5x5 stratified folds (seed 42) and in-fold preprocessing. Each speaker's score
    is the mean predicted probability over the repeats (out-of-fold).
  * The threshold-based metrics use the model's own decision rule, probability >= 0.5, which is
    fixed in advance: nothing is tuned on test speakers. Balanced class weights make 0.5 the
    balanced-error threshold, so sensitivity and specificity are both reported.
  * Feature sets: age only, all metadata, speech, speech (age/sex removed).
  * Reference rows: "always healthy" (the majority-class rule) and the preprint's Slovak full
    model, computed from the confusion matrix we read from its Figure 1(b): TN=735, FP=128,
    FN=18, TP=26. For the preprint, ROC-AUC is the value they report (0.755); average precision
    cannot be computed from a confusion matrix.
  * 95% intervals resample speakers (500 resamples), as in the other scripts.
  * AUC and average precision measure ranking and ignore the threshold; the others depend on it,
    and the class-1 metrics also on prevalence (about 10% patients). That is why accuracy alone
    is misleading here and balanced accuracy and macro-F1 are reported next to it.

Outputs (aggregate numbers only, safe to commit):
  reports/classification_metrics.csv      all ten metrics incl. both per-class F1, with bootstrap CIs
  reports/tables/tab_metrics.tex          LaTeX table used by the report
  reports/tables/metrics_numbers.tex      \\mx... macros used in the report's prose
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED, N_BOOT, N_PCA, C_L2, THRESH = 42, 500, 32, 0.01, 0.5
N_SPLITS, N_REPEATS = 5, int(os.environ.get("EWA_N_REPEATS", 5))
TASKS = ["phonation", "pataka", "picture", "naming"]
TASK_DEFS = {"AD/MCI vs HC": ["AD", "MCI"], "PD vs HC": ["PD"]}
SETS = [("age only", ["age"], False), ("all metadata", ["meta"], False),
        ("speech", ["gmns", "trill"], False), ("speech (age/sex removed)", ["gmns", "trill"], True)]
METRICS = ["accuracy", "sensitivity", "specificity", "precision", "f1_patient", "f1_healthy",
           "macro_f1", "balanced_accuracy", "roc_auc", "average_precision"]

spk = pd.read_csv("cache/speakers_clean.csv")
spl = pd.read_csv("cache/splits.csv")[["SPEAKER_CODE", "split"]]
tf = pd.read_csv("cache/task_features.csv")
trill = np.load("cache/task_trill.npy")
assert len(tf) == len(trill), "task_features.csv and task_trill.npy are misaligned"
df = spk.merge(spl, on="SPEAKER_CODE", how="inner").reset_index(drop=True)
df["lowq"] = df.LOW_QUALITY.astype(int)
df = df.rename(columns={"EDUCATION_YEARS": "edu_years"})
codes = df.SPEAKER_CODE
feat_cols = [c for c in tf.columns if c.startswith(("gm_", "ns_"))]
G = np.hstack([tf[tf.task == t].set_index("SPEAKER_CODE")[feat_cols].reindex(codes).to_numpy(float)
               for t in TASKS])
tr_df = pd.DataFrame(trill)
tr_df["SPEAKER_CODE"] = tf.SPEAKER_CODE.to_numpy()
T = tr_df.groupby("SPEAKER_CODE").mean().reindex(codes).to_numpy(float)
D = df[["age", "male", "edu_years", "rec_days", "lowq"]].to_numpy(float)
BLOCKS = {"age": D[:, [0]], "meta": D, "gmns": G, "trill": T, "agesex": D[:, [0, 1]]}


def prep(name, tr, te):
    X = BLOCKS[name]
    imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X[tr])
    sc = StandardScaler().fit(imp.transform(X[tr]))
    a, b = sc.transform(imp.transform(X[tr])), sc.transform(imp.transform(X[te]))
    if name == "trill":
        pca = PCA(N_PCA, random_state=SEED).fit(a)
        a, b = pca.transform(a), pca.transform(b)
    return a, b


def design(blocks, tr, te, resid):
    parts = [prep(b, tr, te) for b in blocks]
    Xtr, Xte = (np.hstack([p[k] for p in parts]) for k in (0, 1))
    if resid:
        ctr, cte = prep("agesex", tr, te)
        lin = Ridge(alpha=1e-3).fit(ctr, Xtr)
        Xtr, Xte = Xtr - lin.predict(ctr), Xte - lin.predict(cte)
    return Xtr, Xte


def safe(a, b):
    return a / b if b > 0 else np.nan


def confusion_metrics(tp, fp, fn, tn):
    sens, spec, prec = safe(tp, tp + fn), safe(tn, tn + fp), safe(tp, tp + fp)
    prec0 = safe(tn, tn + fn)
    # F1 is 0 when the class is never predicted correctly (as in scikit-learn's zero_division=0)
    f1 = lambda p, r: 0.0 if not (p > 0 and r > 0) else 2 * p * r / (p + r)
    f1_1, f1_0 = f1(prec, sens), f1(prec0, spec)
    return dict(accuracy=safe(tp + tn, tp + tn + fp + fn), sensitivity=sens, specificity=spec,
                precision=prec, f1_patient=f1_1, f1_healthy=f1_0, macro_f1=(f1_0 + f1_1) / 2,
                balanced_accuracy=(sens + spec) / 2)


def all_metrics(y, s, pred):
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    out = confusion_metrics(tp, fp, fn, tn)
    out["roc_auc"], out["average_precision"] = roc_auc_score(y, s), average_precision_score(y, s)
    return out, (tp, fp, fn, tn)


rng = np.random.default_rng(SEED)
rows = []
for task, pos in TASK_DEFS.items():
    print(f"### {task}", flush=True)
    m = np.where(df.group.isin(pos + ["HC"]))[0]
    y_all = df.group.isin(pos).astype(int).to_numpy()
    y = y_all[m]
    boot = [rng.integers(0, len(m), len(m)) for _ in range(N_BOOT)]
    boot = [b for b in boot if 0 < y[b].sum() < len(b)]
    for sname, blocks, resid in SETS:
        oof = np.zeros((N_REPEATS, len(m)))
        rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
        for fold, (tr_l, te_l) in enumerate(rskf.split(m, y)):
            tr, te = m[tr_l], m[te_l]
            Xtr, Xte = design(blocks, tr, te, resid)
            clf = LogisticRegression(C=C_L2, class_weight="balanced", max_iter=3000).fit(Xtr, y_all[tr])
            oof[fold // N_SPLITS, te_l] = clf.predict_proba(Xte)[:, 1]
        s = oof.mean(0)
        est, (tp, fp, fn, tn) = all_metrics(y, s, (s >= THRESH).astype(int))
        bs = [all_metrics(y[b], s[b], (s[b] >= THRESH).astype(int))[0] for b in boot]
        for k in METRICS:
            v = np.array([r[k] for r in bs], float)
            rows.append(dict(task=task, model=f"L2 logistic | {sname}", metric=k, value=round(est[k], 3),
                             lo=round(np.nanpercentile(v, 2.5), 3), hi=round(np.nanpercentile(v, 97.5), 3),
                             tp=tp, fp=fp, fn=fn, tn=tn))
        print(f"  {sname}: acc {est['accuracy']:.3f} sens {est['sensitivity']:.3f} spec {est['specificity']:.3f} "
              f"prec {est['precision']:.3f} bal.acc {est['balanced_accuracy']:.3f} AUC {est['roc_auc']:.3f} "
              f"AP {est['average_precision']:.3f}", flush=True)
    # reference: always predict healthy
    n1, n0 = int(y.sum()), int((1 - y).sum())
    ref = confusion_metrics(0, 0, n1, n0)
    ref["roc_auc"], ref["average_precision"] = 0.5, n1 / len(y)
    for k in METRICS:
        rows.append(dict(task=task, model="always healthy", metric=k,
                         value=round(ref[k], 3) if ref[k] == ref[k] else np.nan,
                         lo=np.nan, hi=np.nan, tp=0, fp=0, fn=n1, tn=n0))

# the preprint's Slovak full model, from its confusion matrix (Figure 1(b))
tp, fp, fn, tn = 26, 128, 18, 735
pre = confusion_metrics(tp, fp, fn, tn)
pre["roc_auc"], pre["average_precision"] = 0.755, np.nan
for k in METRICS:
    rows.append(dict(task="AD/MCI vs HC", model="preprint, Slovak full model", metric=k,
                     value=round(pre[k], 3) if pre[k] == pre[k] else np.nan, lo=np.nan, hi=np.nan,
                     tp=tp, fp=fp, fn=fn, tn=tn))

out = pd.DataFrame(rows)
Path("reports/tables").mkdir(parents=True, exist_ok=True)
out.to_csv("reports/classification_metrics.csv", index=False)
print("wrote reports/classification_metrics.csv")

# ---- LaTeX table: one block per task, one row per model, one column per metric
COLS = [("accuracy", "Acc."), ("sensitivity", "Sens."), ("specificity", "Spec."), ("precision", "Prec."),
        ("macro_f1", "Macro-F1"),
        ("balanced_accuracy", "Bal. acc."), ("roc_auc", "ROC-AUC"), ("average_precision", "AP")]
ORDER = ["age only", "all metadata", "speech", "speech (age/sex removed)"]
lines = ["\\begin{table}[t]", "\\centering\\small", "\\resizebox{\\linewidth}{!}{%",
         "\\begin{tabular}{ll" + "r" * len(COLS) + "}", "\\toprule",
         "Task & Model & " + " & ".join(c for _, c in COLS) + "\\\\"]
for task in TASK_DEFS:
    lines.append("\\midrule")
    models = [f"L2 logistic | {s}" for s in ORDER] + ["always healthy"]
    if task == "AD/MCI vs HC":
        models.append("preprint, Slovak full model")
    for i, mo in enumerate(models):
        g = out[(out.task == task) & (out.model == mo)].set_index("metric")
        cells = []
        for k, _ in COLS:
            v = g.loc[k, "value"]
            cells.append("--" if pd.isna(v) else f"{v:.3f}")
        label = mo.replace("L2 logistic | ", "").replace("always healthy", "always ``healthy''")
        label = label.replace("preprint, Slovak full model", "preprint (Slovak)")
        task_cell = ("AD/MCI" if task.startswith("AD") else "PD") if i == 0 else ""
        lines.append(f"{task_cell} & {label} & " + " & ".join(cells) + "\\\\")
lines += ["\\bottomrule", "\\end{tabular}}",
          "\\caption{Classification metrics at the fixed rule ``predict patient if probability $\\ge 0.5$''"
          " (out-of-fold, L2 logistic regression with balanced class weights). ROC-AUC and average precision"
          " (AP) do not use the threshold."
          " The preprint row uses the confusion matrix read from its Figure~1(b) and its reported AUC.}",
          "\\label{tab:metrics}", "\\end{table}"]
Path("reports/tables/tab_metrics.tex").write_text("\n".join(lines) + "\n")
print("wrote reports/tables/tab_metrics.tex")

# ---- LaTeX macros so the report's prose always matches this run
names = {"age only": "Age", "all metadata": "Meta", "speech": "Speech", "speech (age/sex removed)": "Res"}
mx = {"accuracy": "Acc", "sensitivity": "Sens", "specificity": "Spec", "precision": "Prec", "macro_f1": "MacroF",
      "balanced_accuracy": "BalAcc", "roc_auc": "Auc", "average_precision": "AP", "f1_patient": "FOne"}
mac = []
for task, tn_ in [("AD/MCI vs HC", "Ad"), ("PD vs HC", "Pd")]:
    for mo, mn in names.items():
        g = out[(out.task == task) & (out.model == f"L2 logistic | {mo}")].set_index("metric")
        for k, kn in mx.items():
            mac.append(f"\\newcommand{{\\mx{tn_}{mn}{kn}}}{{{g.loc[k, 'value']:.3f}}}")
    g = out[(out.task == task) & (out.model == "always healthy")].set_index("metric")
    mac.append(f"\\newcommand{{\\mx{tn_}BaseAcc}}{{{g.loc['accuracy', 'value']:.3f}}}")
    mac.append(f"\\newcommand{{\\mx{tn_}BaseMacroF}}{{{g.loc['macro_f1', 'value']:.3f}}}")
    mac.append(f"\\newcommand{{\\mx{tn_}BaseAP}}{{{g.loc['average_precision', 'value']:.3f}}}")
Path("reports/tables/metrics_numbers.tex").write_text("\n".join(mac) + "\n")
print("wrote reports/tables/metrics_numbers.tex")
