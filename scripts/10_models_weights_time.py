"""Phase 6: model weights, running time, and how each method reduces the features.

    python3 scripts/10_models_weights_time.py          (about 10-25 minutes)
    EWA_N_REPEATS=1 python3 scripts/10_models_weights_time.py   (default: 1 x 5 outer folds)

Needs (all in cache/): speakers_clean.csv, splits.csv, task_features.csv, task_trill.npy

Answers three instructor questions
  1. What do the weights look like and how long does each model take?
  2. Which features did the lasso drop, and by how much does each method reduce the features?
  3. Do models we did not cover in class (elastic net, random forest, gradient boosting) do better?

Models (speech features only, same preprocessing and folds as scripts 05 and 08)
  L2 logistic       C = 0.01 fixed
  L1 logistic       lasso, C tuned by inner 3-fold CV
  Elastic net       logistic, saga solver; C and l1_ratio tuned by inner 3-fold CV         (new)
  RBF SVM           C and gamma tuned by inner 3-fold CV
  Random forest     300 trees, min_samples_leaf 3, balanced_subsample; no tuning              (new)
  Gradient boosting HistGradientBoosting, early stopping on a validation slice; no tuning   (new)

What is recorded in every outer fold
  AUC on the test fold; seconds spent tuning (inner CV), fitting the final model, and
  predicting; and a size measure: non-zero weights (linear models), support vectors (SVM),
  tree nodes (forest), boosting iterations (boosting).
  Time is wall-clock on this machine with the joblib workers set by EWA_N_JOBS, so compare
  models with each other, not with another computer.

Weights
  Features are standardised before fitting, so weights are comparable within a model.
  For L2, L1 and elastic net we save the mean weight, its sd across folds and the share of
  folds with a non-zero weight; for the forest, the mean impurity importance.
  The SVM has no primal weights (the model is a sum over support vectors), and boosting has
  none either, so those two report size only.

Feature reduction ("how many features, and at what cost in AUC")
  Trill PCA            2,408 inputs -> 392 (fixed part of every pipeline)
  L1 / elastic net     non-zero weights at the tuned penalty
  Random forest        features needed to reach 90% of total importance
  ANOVA filter         keep the top k = 10, 25, 50, 100 features, then L2 logistic
  Lasso path           every C in L1_GRID without tuning: features kept versus AUC

Outputs (aggregate numbers only, safe to commit):
  reports/models_timing.csv           one row per task x outer fold x model
  reports/models_summary.csv          per task x model: mean/sd AUC, times, size, hyperparameters
  reports/models_feature_weights.csv  per task x feature: weights, selection frequency, importance
  reports/models_feature_reduction.csv   method x setting: features kept (mean), AUC
  reports/models_lasso_dropped.csv    how many features the lasso dropped, by speech task and family
  reports/figures/fig6_models.{png,pdf}
"""
import os
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
SEED, N_PCA = 42, 32
C_L2 = 0.01
N_SPLITS, N_REPEATS = 5, int(os.environ.get("EWA_N_REPEATS", 1))
N_INNER = 3
N_JOBS = int(os.environ.get("EWA_N_JOBS", -1))
TASKS = ["phonation", "pataka", "picture", "naming"]
L1_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
EN_C_GRID, EN_L1_RATIOS = [0.03, 0.1, 0.3], [0.3, 0.7]
SVM_C_GRID = [0.1, 1.0, 10.0]
SVM_GAMMA_FACTORS = [0.1, 1.0, 10.0]
FILTER_K = [10, 25, 50, 100]
TASK_DEFS = {"AD/MCI vs HC": ["AD", "MCI"], "PD vs HC": ["PD"]}
MODELS = ["L2 logistic", "L1 logistic", "Elastic net", "RBF SVM", "Random forest", "Gradient boosting"]
LINEAR = ["L2 logistic", "L1 logistic", "Elastic net"]

# ------------------------------------------------------------------ load (as in script 08)
spk = pd.read_csv("cache/speakers_clean.csv")
spl = pd.read_csv("cache/splits.csv")[["SPEAKER_CODE", "split"]]
tf = pd.read_csv("cache/task_features.csv")
trill = np.load("cache/task_trill.npy")
assert len(tf) == len(trill), "task_features.csv and task_trill.npy are misaligned"

df = spk.merge(spl, on="SPEAKER_CODE", how="inner").reset_index(drop=True)
codes = df.SPEAKER_CODE
feat_cols = [c for c in tf.columns if c.startswith(("gm_", "ns_"))]
G = np.hstack([
    tf[tf.task == t].set_index("SPEAKER_CODE")[feat_cols].reindex(codes).to_numpy(float)
    for t in TASKS])
GM_NAMES = [f"{t}:{c}" for t in TASKS for c in feat_cols]
N_GM = G.shape[1]
ALL_NAMES = GM_NAMES + [f"trill_pc{i + 1}" for i in range(N_PCA)]
FAMILY = [n.split(":")[1].split("_")[0] if ":" in n else "trill" for n in ALL_NAMES]   # gm / ns / trill
SPEECH_TASK = [n.split(":")[0] if ":" in n else "trill" for n in ALL_NAMES]
tr_df = pd.DataFrame(trill)
tr_df["SPEAKER_CODE"] = tf.SPEAKER_CODE.to_numpy()
T = tr_df.groupby("SPEAKER_CODE").mean().reindex(codes).to_numpy(float)
N_RAW = N_GM + T.shape[1]          # inputs before the Trill PCA
BLOCKS = {"gmns": G, "trill": T}


def prep(name, tr, te):
    X = BLOCKS[name]
    imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X[tr])
    sc = StandardScaler().fit(imp.transform(X[tr]))
    a, b = sc.transform(imp.transform(X[tr])), sc.transform(imp.transform(X[te]))
    if name == "trill":
        pca = PCA(N_PCA, random_state=SEED).fit(a)
        a, b = pca.transform(a), pca.transform(b)
    return a, b


def design(tr, te):
    parts = [prep(b, tr, te) for b in ("gmns", "trill")]
    return np.hstack([p[0] for p in parts]), np.hstack([p[1] for p in parts])


def tuned(base, grid, Xtr, ytr):
    """Inner-CV search on the training rows. Returns (best params, seconds spent searching)."""
    inner = StratifiedKFold(N_INNER, shuffle=True, random_state=SEED)
    t0 = time.perf_counter()
    gs = GridSearchCV(base, grid, scoring="roc_auc", cv=inner, n_jobs=N_JOBS, refit=False).fit(Xtr, ytr)
    return dict(gs.best_params_), time.perf_counter() - t0


def fit_model(name, Xtr, ytr):
    """Return (classifier, params, seconds tuning, seconds fitting the final model)."""
    t_tune, params = 0.0, {}
    if name == "L2 logistic":
        mk = lambda p: LogisticRegression(C=C_L2, class_weight="balanced", max_iter=3000)
        params = {"C": C_L2}
    elif name == "L1 logistic":
        base = LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced", max_iter=5000)
        params, t_tune = tuned(base, {"C": L1_GRID}, Xtr, ytr)
        mk = lambda p: LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced",
                                          max_iter=5000, **p)
    elif name == "Elastic net":
        base = LogisticRegression(penalty="elasticnet", solver="saga", class_weight="balanced", max_iter=2000)
        params, t_tune = tuned(base, {"C": EN_C_GRID, "l1_ratio": EN_L1_RATIOS}, Xtr, ytr)
        mk = lambda p: LogisticRegression(penalty="elasticnet", solver="saga", class_weight="balanced",
                                          max_iter=2000, **p)
    elif name == "RBF SVM":
        g0 = 1.0 / (Xtr.shape[1] * Xtr.var())
        params, t_tune = tuned(SVC(kernel="rbf", class_weight="balanced"),
                               {"C": SVM_C_GRID, "gamma": [g0 * f for f in SVM_GAMMA_FACTORS]}, Xtr, ytr)
        mk = lambda p: SVC(kernel="rbf", class_weight="balanced", **p)
        params = {**params, "gamma_factor": round(params["gamma"] / g0, 3)}
        fit_params = {k: v for k, v in params.items() if k != "gamma_factor"}
        t0 = time.perf_counter()
        clf = mk(fit_params).fit(Xtr, ytr)
        return clf, params, t_tune, time.perf_counter() - t0
    elif name == "Random forest":
        mk = lambda p: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                              class_weight="balanced_subsample", n_jobs=N_JOBS,
                                              random_state=SEED)
        params = {"n_estimators": 300, "min_samples_leaf": 3}
    else:
        mk = lambda p: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=8,
                                                      early_stopping=True, validation_fraction=0.15,
                                                      n_iter_no_change=20, class_weight="balanced",
                                                      random_state=SEED)
        params = {"max_iter": 300, "learning_rate": 0.05}
    t0 = time.perf_counter()
    clf = mk(params).fit(Xtr, ytr)
    return clf, params, t_tune, time.perf_counter() - t0


def score(clf, X):
    return clf.decision_function(X) if isinstance(clf, SVC) else clf.predict_proba(X)[:, 1]


def size_of(name, clf):
    """A model-size measure and its label."""
    if name in LINEAR:
        return int((clf.coef_.ravel() != 0).sum()), "non-zero weights"
    if name == "RBF SVM":
        return int(clf.n_support_.sum()), "support vectors"
    if name == "Random forest":
        return int(sum(t.tree_.node_count for t in clf.estimators_)), "tree nodes"
    return int(clf.n_iter_), "boosting iterations"


rows, fr_rows, w_rows, drop_rows = [], [], [], []

for task, pos_groups in TASK_DEFS.items():
    print(f"\n### {task}", flush=True)
    m = np.where(df.group.isin(pos_groups + ["HC"]))[0]
    y_all = df.group.isin(pos_groups).astype(int).to_numpy()
    y = y_all[m]
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    n_folds = N_SPLITS * N_REPEATS
    p = len(ALL_NAMES)
    wsum = {k: np.zeros((n_folds, p)) for k in ["L2 logistic", "L1 logistic", "Elastic net", "Random forest"]}
    reduction = []                                   # (method, setting, n_kept, auc) per fold
    for fold, (tr_l, te_l) in enumerate(rskf.split(m, y)):
        tr, te = m[tr_l], m[te_l]
        Xtr, Xte = design(tr, te)
        ytr, yte = y_all[tr], y_all[te]
        for name in MODELS:
            clf, params, t_tune, t_fit = fit_model(name, Xtr, ytr)
            t0 = time.perf_counter()
            s = score(clf, Xte)
            t_pred = time.perf_counter() - t0
            size, size_label = size_of(name, clf)
            auc = roc_auc_score(yte, s)
            rows.append(dict(task=task, fold=fold, model=name, auc=round(auc, 4),
                             seconds_tuning=round(t_tune, 3), seconds_fit=round(t_fit, 3),
                             seconds_predict=round(t_pred, 4), seconds_total=round(t_tune + t_fit, 3),
                             size=size, size_label=size_label, params=str(params)))
            if name in LINEAR:
                wsum[name][fold] = clf.coef_.ravel()
            if name == "Random forest":
                wsum[name][fold] = clf.feature_importances_
                imp = np.sort(clf.feature_importances_)[::-1]
                reduction.append(("Random forest", "features for 90% of importance",
                                  int(np.searchsorted(np.cumsum(imp), 0.9) + 1), auc))
            if name in ("L1 logistic", "Elastic net"):
                reduction.append((name, "tuned penalty", size, auc))
        # lasso path (no tuning): features kept vs AUC for each C
        for C in L1_GRID:
            clf = LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced",
                                     max_iter=5000, C=C).fit(Xtr, ytr)
            reduction.append(("Lasso path", f"C={C}", int((clf.coef_.ravel() != 0).sum()),
                              roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])))
        # ANOVA filter + L2 logistic
        for k in FILTER_K:
            sel = SelectKBest(f_classif, k=k).fit(Xtr, ytr)
            clf = LogisticRegression(C=C_L2, class_weight="balanced", max_iter=3000).fit(sel.transform(Xtr), ytr)
            reduction.append(("ANOVA filter + L2", f"top {k}", k,
                              roc_auc_score(yte, clf.predict_proba(sel.transform(Xte))[:, 1])))
        print(f"  fold {fold + 1}/{n_folds} done", flush=True)

    # ---------------- feature reduction table
    fr_rows.append(dict(task=task, method="Trill PCA", setting="2048 -> 32 components",
                        features_in=N_RAW, features_kept=N_GM + N_PCA, pct_removed=round(100 * (1 - (N_GM + N_PCA) / N_RAW), 1),
                        auc=np.nan, auc_sd=np.nan))
    red = pd.DataFrame(reduction, columns=["method", "setting", "kept", "auc"])
    for (meth, setting), g in red.groupby(["method", "setting"], sort=False):
        fr_rows.append(dict(task=task, method=meth, setting=setting, features_in=p,
                            features_kept=round(float(g.kept.mean()), 1),
                            pct_removed=round(100 * (1 - g.kept.mean() / p), 1),
                            auc=round(float(g.auc.mean()), 3), auc_sd=round(float(g.auc.std()), 3)))

    # ---------------- weights table
    w_l1, w_en = wsum["L1 logistic"], wsum["Elastic net"]
    for j, name in enumerate(ALL_NAMES):
        w_rows.append(dict(task=task, feature=name, speech_task=SPEECH_TASK[j], family=FAMILY[j],
                           w_l2_mean=round(wsum["L2 logistic"][:, j].mean(), 4),
                           w_l1_mean=round(w_l1[:, j].mean(), 4), w_l1_sd=round(w_l1[:, j].std(), 4),
                           l1_share_folds_nonzero=round(float((w_l1[:, j] != 0).mean()), 3),
                           w_en_mean=round(w_en[:, j].mean(), 4),
                           en_share_folds_nonzero=round(float((w_en[:, j] != 0).mean()), 3),
                           rf_importance_mean=round(wsum["Random forest"][:, j].mean(), 5)))

    # ---------------- how much the lasso dropped, by speech task and by family
    wt = pd.DataFrame([r for r in w_rows if r["task"] == task])
    wt = wt[wt.family != "trill"]
    for key in ("speech_task", "family"):
        for grp, g in wt.groupby(key, sort=False):
            f = g.l1_share_folds_nonzero
            drop_rows.append(dict(task=task, grouping=key, group=grp, n_features=len(g),
                                  never_kept=int((f == 0).sum()), kept_under_20pct=int((f < 0.2).sum()),
                                  kept_80pct_or_more=int((f >= 0.8).sum()),
                                  mean_share_folds_kept=round(float(f.mean()), 3)))
    tw = wt.copy()
    tw["abs_l1"] = tw.w_l1_mean.abs()
    top = lambda col, n=20: set(tw.nlargest(n, col).feature)
    j = lambda a, b: len(a & b) / len(a | b)
    print(f"  top-20 overlap (Jaccard): L1 vs elastic net {j(top('abs_l1'), top('en_share_folds_nonzero')):.2f}, "
          f"L1 vs forest {j(top('abs_l1'), top('rf_importance_mean')):.2f}")

# ------------------------------------------------------------------ save + print
Path("reports/figures").mkdir(parents=True, exist_ok=True)
timing = pd.DataFrame(rows)
summary = (timing.groupby(["task", "model"], sort=False)
           .agg(auc_mean=("auc", "mean"), auc_sd=("auc", "std"),
                seconds_tuning=("seconds_tuning", "mean"), seconds_fit=("seconds_fit", "mean"),
                seconds_predict=("seconds_predict", "mean"), seconds_total=("seconds_total", "mean"),
                size=("size", "mean"), size_label=("size_label", "first"),
                params_most_common=("params", lambda s: Counter(s).most_common(1)[0][0]))
           .round(4).reset_index())
out = {"models_timing": timing, "models_summary": summary, "models_feature_weights": pd.DataFrame(w_rows),
       "models_feature_reduction": pd.DataFrame(fr_rows), "models_lasso_dropped": pd.DataFrame(drop_rows)}
for name, d in out.items():
    d.to_csv(f"reports/{name}.csv", index=False)
    print("wrote", f"reports/{name}.csv")

pd.set_option("display.width", 240)
pd.set_option("display.max_colwidth", 60)
print("\n##### AUC, time and size per model (mean over outer folds)")
print(summary.drop(columns=["params_most_common"]).to_string(index=False))
print("\n##### Feature reduction")
print(out["models_feature_reduction"].to_string(index=False))
print("\n##### What the lasso dropped (GeMAPS + NeuroSpeech features only)")
print(out["models_lasso_dropped"].to_string(index=False))

# ------------------------------------------------------------------ figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"L2 logistic": "#2a78d6", "L1 logistic": "#eb6834", "Elastic net": "#d9a21b",
       "RBF SVM": "#7a4bc2", "Random forest": "#2f9e63", "Gradient boosting": "#8a8985"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e3e2dd", "figure.facecolor": "white"})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.1, 1.1, 1.3]})
for a, task in zip(ax[:2], TASK_DEFS):
    s = summary[summary.task == task].set_index("model").loc[MODELS]
    y_pos = np.arange(len(MODELS))
    a.barh(y_pos, s.seconds_fit.clip(lower=1e-3), color=[COL[m] for m in MODELS], label="final fit")
    a.barh(y_pos, s.seconds_tuning, left=s.seconds_fit.clip(lower=1e-3), color="#cfcdc6", label="tuning (inner CV)")
    a.set_xscale("log")
    a.set_yticks(y_pos)
    a.set_yticklabels(MODELS if a is ax[0] else [])
    a.invert_yaxis()
    a.set_xlabel("seconds per outer fold (log scale)")
    a.set_title(f"{task}: running time")
    for yy, (_, r) in zip(y_pos, s.iterrows()):
        a.text(r.seconds_fit + r.seconds_tuning, yy, f"  AUC {r.auc_mean:.3f}", va="center", fontsize=9)
    a.set_xlim(left=1e-3, right=a.get_xlim()[1] * 6)
a = ax[2]
fr = out["models_feature_reduction"]
for task, ls in zip(TASK_DEFS, ["-", "--"]):
    g = fr[(fr.task == task) & fr.method.isin(["Lasso path", "ANOVA filter + L2"])]
    for meth, col in [("Lasso path", COL["L1 logistic"]), ("ANOVA filter + L2", "#52514e")]:
        h = g[g.method == meth].sort_values("features_kept")
        a.plot(h.features_kept, h.auc, ls, marker="o", color=col, label=f"{meth} ({task.split(' ')[0]})")
a.set_xscale("log")
a.set_xlabel("features kept (of 392, log scale)")
a.set_ylabel("test-fold AUC")
a.set_title("Features kept versus AUC")
a.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig("reports/figures/fig6_models.png", dpi=200)
fig.savefig("reports/figures/fig6_models.pdf")
print("wrote reports/figures/fig6_models.{png,pdf}")
