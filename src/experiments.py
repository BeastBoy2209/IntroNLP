"""
Evaluation evidence for the project defense. Writes only into reports/defense/.
Does not modify models/ or data/.

  1. Model selection: stratified 5-fold CV on the training split (TF-IDF refit per fold,
     contrast sentences only in the fitting folds). Includes C grids for LR and LinearSVC.
  2. Loss / metric curves over solver iterations (Logistic Regression, LinearSVC).
  3. Learning curve over training-set size (ensemble).
  4. Final held-out test report: baselines vs proposed vs full system, bootstrap 95% CI,
     per-class metrics, confusion matrix, ROC-AUC / PR-AUC, error examples.
  5. Leakage checks between train and test.
  6. Configuration read from the fitted objects, size, time, memory, hardware.
  7. Data card.  8. Official Jigsaw test split (never used before).  9. Cache consistency, reliability.

Usage:  python src/experiments.py            (all steps, about 8 minutes)
        python src/experiments.py test        (selected steps only)
"""
import json
import os
import platform
import subprocess
import sys
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.features import build_tfidf_vectorizer, get_veiled_toxicity_calibration_records
from src.preprocessing import TextPreprocessor

OUT = os.path.join(ROOT, "reports", "defense")
SEED = 42
LABELS = ["Normal", "Toxic", "Spam"]


def logreg(C=2.0, max_iter=1000):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=max_iter, random_state=SEED)


def svm(C=1.0, max_iter=1000):
    return LinearSVC(C=C, class_weight="balanced", max_iter=max_iter, random_state=SEED)


def ensemble():
    return VotingClassifier(
        estimators=[("lr", logreg()), ("svm", CalibratedClassifierCV(svm(), method="sigmoid", cv=3))],
        voting="soft")


def candidates():
    return {
        "Majority class": DummyClassifier(strategy="most_frequent"),
        "Multinomial NB": MultinomialNB(alpha=0.1),
        "Complement NB": ComplementNB(alpha=0.5),
        "Logistic Regression": logreg(),
        "Linear SVM": svm(),
        "Calibrated SVM": CalibratedClassifierCV(svm(), method="sigmoid", cv=3),
        "Ensemble (LR + cal. SVM)": ensemble(),
    }


def load():
    train = pd.read_csv(os.path.join(ROOT, "data/processed/train_cleaned.csv"))
    test = pd.read_csv(os.path.join(ROOT, "data/processed/test_cleaned.csv"))
    for df in (train, test):
        df["cleaned_text"] = df["cleaned_text"].fillna("")
    prep = TextPreprocessor(lemmatize=True, preserve_negations=True, resolve_veiled_toxicity=True)
    calib = get_veiled_toxicity_calibration_records()
    calib["cleaned_text"] = calib["text"].apply(prep.transform)
    return train, test, calib, prep


def vectorize(fit_df, *others):
    vec = build_tfidf_vectorizer(max_features=50000, ngram_range=(1, 3))
    X = vec.fit_transform(fit_df["cleaned_text"])
    return (X, *[vec.transform(o["cleaned_text"]) for o in others])


def folds(train):
    return list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train, train["label"]))


# ---------------------------------------------------------------- 1. cross-validation
def cross_validation(train, calib):
    rows, grid = [], []
    for k, (i_fit, i_val) in enumerate(folds(train)):
        fit = pd.concat([train.iloc[i_fit], calib], ignore_index=True)
        val = train.iloc[i_val]
        X_fit, X_val = vectorize(fit, val)
        for name, model in candidates().items():
            model.fit(X_fit, fit["label"])
            pred = model.predict(X_val)
            rows.append({"fold": k, "model": name,
                         "accuracy": accuracy_score(val["label"], pred),
                         "macro_f1": f1_score(val["label"], pred, average="macro"),
                         **dict(zip(("normal_f1", "toxic_f1", "spam_f1"),
                                    f1_score(val["label"], pred, average=None, labels=LABELS)))})
        for family, make, values in (("LR", logreg, [0.1, 0.5, 1, 2, 4, 8, 16]),
                                     ("SVM", svm, [0.05, 0.1, 0.25, 0.5, 1, 2, 4])):
            for C in values:
                m = make(C=C).fit(X_fit, fit["label"])
                grid.append({"fold": k, "model": family, "C": C,
                             "train_macro_f1": f1_score(fit["label"], m.predict(X_fit), average="macro"),
                             "val_macro_f1": f1_score(val["label"], m.predict(X_val), average="macro")})
        print(f"  fold {k + 1}/5 done", flush=True)
    rows, grid = pd.DataFrame(rows), pd.DataFrame(grid)
    rows.to_csv(os.path.join(OUT, "cv_folds.csv"), index=False)
    summary = rows.groupby("model")[["accuracy", "macro_f1", "normal_f1", "toxic_f1", "spam_f1"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.sort_values("macro_f1_mean", ascending=False)
    summary.to_csv(os.path.join(OUT, "cv_summary.csv"))
    c_summary = grid.groupby(["model", "C"])[["train_macro_f1", "val_macro_f1"]].agg(["mean", "std"])
    c_summary.columns = ["_".join(c) for c in c_summary.columns]
    c_summary.to_csv(os.path.join(OUT, "cv_c_grid.csv"))
    piv = rows.pivot(index="fold", columns="model", values="macro_f1")
    diff = piv["Ensemble (LR + cal. SVM)"] - piv["Logistic Regression"]
    return {"summary": summary.reset_index().to_dict("records"),
            "c_grid": c_summary.reset_index().to_dict("records"),
            "ensemble_minus_lr_per_fold": diff.round(5).tolist()}


# ---------------------------------------------------------------- 2. curves over iterations
def iteration_curves(train, calib):
    i_fit, i_val = folds(train)[0]
    fit = pd.concat([train.iloc[i_fit], calib], ignore_index=True)
    val = train.iloc[i_val]
    X_fit, X_val = vectorize(fit, val)
    y_fit, y_val = fit["label"], val["label"]
    w_fit = compute_sample_weight("balanced", y_fit)
    classes = np.array(sorted(y_fit.unique()))
    weight_of = {c: w_fit[(y_fit == c).to_numpy().argmax()] for c in classes}
    w_val = y_val.map(weight_of).to_numpy()

    out = {"split": f"CV fold 1: fit {len(fit)}, validation {len(val)}", "lr": [], "svm": []}
    full = logreg().fit(X_fit, y_fit)
    n_iter = int(np.max(full.n_iter_))
    steps = sorted({k for k in [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200] if k < n_iter} | {n_iter})
    for k in steps:
        m = logreg(max_iter=k).fit(X_fit, y_fit)
        out["lr"].append({
            "iteration": k,
            "train_loss": log_loss(y_fit, m.predict_proba(X_fit), sample_weight=w_fit, labels=classes),
            "val_loss": log_loss(y_val, m.predict_proba(X_val), sample_weight=w_val, labels=classes),
            "train_macro_f1": f1_score(y_fit, m.predict(X_fit), average="macro"),
            "val_macro_f1": f1_score(y_val, m.predict(X_val), average="macro")})

    def sq_hinge(m, X, y, w):
        scores = m.decision_function(X)
        Y = np.where(y.to_numpy()[:, None] == m.classes_[None, :], 1.0, -1.0)
        return float(np.average((np.maximum(0, 1 - Y * scores) ** 2).sum(axis=1), weights=w))

    full = svm().fit(X_fit, y_fit)
    n_iter = int(np.max(full.n_iter_))
    steps = sorted({k for k in [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100] if k < n_iter} | {n_iter})
    for k in steps:
        m = svm(max_iter=k).fit(X_fit, y_fit)
        out["svm"].append({
            "iteration": k,
            "train_loss": sq_hinge(m, X_fit, y_fit, w_fit),
            "val_loss": sq_hinge(m, X_val, y_val, w_val),
            "train_macro_f1": f1_score(y_fit, m.predict(X_fit), average="macro"),
            "val_macro_f1": f1_score(y_val, m.predict(X_val), average="macro")})
    return out


# ---------------------------------------------------------------- 3. learning curve
def learning_curve(train, calib):
    rows = []
    for k, (i_fit, i_val) in enumerate(folds(train)):
        pool, val = train.iloc[i_fit], train.iloc[i_val]
        for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
            sub = pool if frac == 1.0 else train_test_split(
                pool, train_size=frac, stratify=pool["label"], random_state=SEED)[0]
            fit = pd.concat([sub, calib], ignore_index=True)
            X_fit, X_val = vectorize(fit, val)
            m = ensemble().fit(X_fit, fit["label"])
            rows.append({"fold": k, "fraction": frac, "n": len(fit),
                         "train_macro_f1": f1_score(fit["label"], m.predict(X_fit), average="macro"),
                         "val_macro_f1": f1_score(val["label"], m.predict(X_val), average="macro")})
        print(f"  learning curve fold {k + 1}/5 done", flush=True)
    s = pd.DataFrame(rows).groupby("fraction")[["n", "train_macro_f1", "val_macro_f1"]].mean()
    s.to_csv(os.path.join(OUT, "learning_curve.csv"))
    return s.reset_index().to_dict("records")


# ---------------------------------------------------------------- 4. final test report
def scores(y, pred):
    return {"accuracy": accuracy_score(y, pred),
            "macro_precision": precision_score(y, pred, average="macro", zero_division=0),
            "macro_recall": recall_score(y, pred, average="macro", zero_division=0),
            "macro_f1": f1_score(y, pred, average="macro"),
            "weighted_f1": f1_score(y, pred, average="weighted")}


def test_report(train, test, calib):
    from src.moderation import get_pipeline
    vec = joblib.load(os.path.join(ROOT, "models/tfidf_vectorizer.joblib"))
    prod = joblib.load(os.path.join(ROOT, "models/production_model.joblib"))
    fit = pd.concat([train, calib], ignore_index=True)
    X_fit, X_test = vec.transform(fit["cleaned_text"]), vec.transform(test["cleaned_text"])
    y = test["label"].to_numpy()

    dummy = DummyClassifier(strategy="most_frequent").fit(X_fit, fit["label"])
    lr = logreg().fit(X_fit, fit["label"])
    verdicts = get_pipeline().analyze_batch(test["text"].astype(str).tolist())
    preds = {"Majority class": dummy.predict(X_test),
             "Logistic Regression": lr.predict(X_test),
             "Ensemble (proposed)": prod.predict(X_test),
             "Full system (model + rules)": np.array([v.label for v in verdicts])}

    rng = np.random.default_rng(SEED)
    boot = {n: [] for n in preds}
    delta = []
    for _ in range(1000):
        idx = rng.integers(0, len(y), len(y))
        for n, p in preds.items():
            boot[n].append(f1_score(y[idx], p[idx], average="macro", labels=LABELS, zero_division=0))
        delta.append(boot["Ensemble (proposed)"][-1] - boot["Logistic Regression"][-1])
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

    report = {"n": len(y), "models": {}}
    for n, p in preds.items():
        report["models"][n] = {**scores(y, p), "macro_f1_ci95": ci(boot[n]),
                               "per_class": classification_report(y, p, output_dict=True, zero_division=0),
                               "confusion": confusion_matrix(y, p, labels=LABELS).tolist()}
    report["ensemble_minus_lr_macro_f1"] = {
        "point": report["models"]["Ensemble (proposed)"]["macro_f1"] - report["models"]["Logistic Regression"]["macro_f1"],
        "ci95": ci(delta)}
    a, b = preds["Ensemble (proposed)"] == y, preds["Logistic Regression"] == y
    report["only_ensemble_correct"] = int((a & ~b).sum())
    report["only_lr_correct"] = int((~a & b).sum())

    report["auc"] = {}
    for name, model in (("Ensemble (proposed)", prod), ("Logistic Regression", lr)):
        P = model.predict_proba(X_test)
        report["auc"][name] = {c: {"roc_auc": roc_auc_score(y == c, P[:, i]),
                                   "pr_auc": average_precision_score(y == c, P[:, i]),
                                   "prevalence": float(np.mean(y == c))}
                               for i, c in enumerate(model.classes_)}

    # error analysis: length slices and a table of examples
    P = prod.predict_proba(X_test)
    err = test[["text", "cleaned_text", "label"]].copy()
    err["predicted"] = preds["Ensemble (proposed)"]
    err["confidence"] = P.max(axis=1)
    err["chars"] = err["text"].astype(str).str.len()
    err["correct"] = err["label"] == err["predicted"]
    err.sort_values("confidence", ascending=False).to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)
    bins = pd.cut(err["chars"], [0, 80, 200, 600, 10 ** 7], labels=["1-80", "81-200", "201-600", "601+"])
    slices = []
    for b_name, g in err.groupby(bins, observed=True):
        tox, nor = g[g.label == "Toxic"], g[g.label == "Normal"]
        slices.append({"chars": str(b_name), "n": len(g), "error_rate": float(1 - g.correct.mean()),
                       "toxic_n": len(tox), "toxic_missed_rate": float(1 - tox.correct.mean()) if len(tox) else None,
                       "normal_n": len(nor), "normal_flagged_rate": float(1 - nor.correct.mean()) if len(nor) else None})
    report["error_by_length"] = slices
    return report


# ---------------------------------------------------------------- 5. leakage
def leakage(train, test, calib):
    train_clean = set(train["cleaned_text"]) - {""}
    raw_overlap = len(set(train["text"].astype(str)) & set(test["text"].astype(str)))
    dup_mask = test["cleaned_text"].isin(train_clean).to_numpy()
    vec = joblib.load(os.path.join(ROOT, "models/tfidf_vectorizer.joblib"))
    prod = joblib.load(os.path.join(ROOT, "models/production_model.joblib"))
    A = vec.transform(train["cleaned_text"]).T.tocsc()
    B = vec.transform(test["cleaned_text"]).tocsr()
    best = np.zeros(B.shape[0])
    for s in range(0, B.shape[0], 1000):
        sim = (B[s:s + 1000] @ A).max(axis=1)
        best[s:s + 1000] = np.asarray(sim.todense()).ravel()
    y = test["label"].to_numpy()
    pred = prod.predict(B)
    out = {"identical_raw_text": raw_overlap,
           "identical_after_preprocessing": int(dup_mask.sum()),
           "empty_after_preprocessing_test": int((test["cleaned_text"] == "").sum()),
           "note": "cosine similarity between TF-IDF vectors of each test message and its closest training message"}
    for t in (0.9, 0.95):
        keep = best < t
        out[f"cosine_ge_{t}"] = {"test_rows": int((~keep).sum()),
                                 "by_class": pd.Series(y[~keep]).value_counts().to_dict(),
                                 "macro_f1_without_them": f1_score(y[keep], pred[keep], average="macro")}
    out["macro_f1_all"] = f1_score(y, pred, average="macro")
    return out


# ---------------------------------------------------------------- 6. configuration and cost
def configuration(train, test, calib):
    from src.moderation import get_pipeline
    vec = joblib.load(os.path.join(ROOT, "models/tfidf_vectorizer.joblib"))
    prod = joblib.load(os.path.join(ROOT, "models/production_model.joblib"))
    fit = pd.concat([train, calib], ignore_index=True)
    X_fit = vec.transform(fit["cleaned_text"])
    lr = prod.named_estimators_["lr"]
    cal = prod.named_estimators_["svm"]
    svms = [c.estimator for c in cal.calibrated_classifiers_]
    n_lr = lr.coef_.size + lr.intercept_.size
    n_svm = sum(m.coef_.size + m.intercept_.size for m in svms)
    n_cal = sum(2 * len(c.calibrators) for c in cal.calibrated_classifiers_)
    times, vec_times = [], []
    for _ in range(3):
        t = time.perf_counter()
        build_tfidf_vectorizer(max_features=50000, ngram_range=(1, 3)).fit_transform(fit["cleaned_text"])
        vec_times.append(time.perf_counter() - t)
        t = time.perf_counter()
        ensemble().fit(X_fit, fit["label"])
        times.append(time.perf_counter() - t)
    pipe = get_pipeline()
    texts = test["text"].astype(str).sample(1000, random_state=SEED).tolist()
    pipe.analyze(texts[0])
    lat = []
    for s in texts:
        t = time.perf_counter()
        pipe.analyze(s)
        lat.append((time.perf_counter() - t) * 1000)
    t = time.perf_counter()
    pipe.analyze_batch(texts)
    batch = len(texts) / (time.perf_counter() - t)
    sh = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()
    code = ("import resource,sys;sys.path.insert(0,{r!r});from src.experiments import load,ensemble;"
            "import joblib,pandas as pd;tr,te,ca,_=load();v=joblib.load({r!r}+'/models/tfidf_vectorizer.joblib');"
            "f=pd.concat([tr,ca]);ensemble().fit(v.transform(f.cleaned_text),f.label);"
            "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)").format(r=ROOT)
    rss = int(sh(sys.executable, "-c", code).splitlines()[-1])
    if platform.system() != "Darwin":
        rss *= 1024
    return {
        "logistic_regression": {"solver": lr.solver, "penalty": "L2", "C": lr.C, "tol": lr.tol,
                                "max_iter": lr.max_iter, "iterations_used": int(np.max(lr.n_iter_)),
                                "loss": "multinomial cross-entropy (class weighted)", "parameters": int(n_lr)},
        "linear_svm": {"loss": svms[0].loss, "penalty": svms[0].penalty, "C": svms[0].C, "tol": svms[0].tol,
                       "dual": str(svms[0].dual), "max_iter": svms[0].max_iter,
                       "iterations_used_per_fold": [int(np.max(m.n_iter_)) for m in svms],
                       "copies": len(svms), "parameters": int(n_svm), "calibration_parameters": int(n_cal)},
        "total_parameters": int(n_lr + n_svm + n_cal),
        "file_mb": {f: round(os.path.getsize(os.path.join(ROOT, "models", f)) / 1e6, 2)
                    for f in ("tfidf_vectorizer.joblib", "production_model.joblib")},
        "train_matrix": {"rows": X_fit.shape[0], "features": X_fit.shape[1], "nonzeros": int(X_fit.nnz),
                         "avg_nonzeros_per_message": float(X_fit.nnz / X_fit.shape[0])},
        "tfidf_fit_seconds": [round(v, 2) for v in vec_times],
        "ensemble_fit_seconds": [round(v, 2) for v in times],
        "peak_memory_mb_training_process": round(rss / 1e6),
        "full_pipeline_latency_ms": {"n": len(lat), "median": float(np.median(lat)),
                                     "p95": float(np.percentile(lat, 95)), "batch_messages_per_s": batch},
        "hardware": {"cpu": sh("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
                     "cores": os.cpu_count(),
                     "ram_gb": round(int(sh("sysctl", "-n", "hw.memsize") or 0) / 2 ** 30), "gpu_used": False},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "seed": SEED,
    }


# ---------------------------------------------------------------- 7. data card
def data_card(train, test, calib):
    jig = pd.read_csv(os.path.join(ROOT, "data/raw/train.csv"))
    sms = pd.read_csv(os.path.join(ROOT, "data/raw/spam_spam.csv"), encoding="latin-1")
    flags = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    toxic = jig[flags].sum(axis=1) > 0
    spam = sms[sms.v1 == "spam"]
    df = pd.concat([train, test], ignore_index=True)
    words = df.text.astype(str).str.split().str.len()
    return {"jigsaw_rows": len(jig), "jigsaw_toxic": int(toxic.sum()),
            "jigsaw_missing_text": int(jig.comment_text.isna().sum()),
            "jigsaw_flag_counts": {f: int(jig[f].sum()) for f in flags},
            "sms_rows": len(sms), "sms_spam": len(spam), "sms_spam_unique": int(spam.v2.nunique()),
            "sms_missing_text": int(sms.v2.isna().sum()), "total_after_dedup": len(df),
            "median_words": float(words.median()), "p95_words": float(words.quantile(0.95)),
            "median_words_by_class": df.assign(w=words).groupby("label").w.median().to_dict()}


# ---------------------------------------------------------------- 8. second test set, never used before
def external_test(train, test, calib):
    """Official Jigsaw test split (data/raw/test.csv + test_labels.csv). It was not read by any
    training, selection or evaluation script of this project before. Rows labelled -1 are unscored
    by the dataset authors. It has no Spam class."""
    from src.moderation import get_pipeline
    x = pd.read_csv(os.path.join(ROOT, "data/raw/test.csv"))
    lab = pd.read_csv(os.path.join(ROOT, "data/raw/test_labels.csv"))
    d = x.merge(lab, on="id")
    flags = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    d = d[d["toxic"] != -1].reset_index(drop=True)
    d["label"] = np.where(d[flags].sum(axis=1) > 0, "Toxic", "Normal")
    seen = set(train["text"].astype(str)) | set(test["text"].astype(str))
    overlap = d.comment_text.isin(seen)
    d = d[~overlap].reset_index(drop=True)
    prep = TextPreprocessor(lemmatize=True, preserve_negations=True, resolve_veiled_toxicity=True)
    vec = joblib.load(os.path.join(ROOT, "models/tfidf_vectorizer.joblib"))
    prod = joblib.load(os.path.join(ROOT, "models/production_model.joblib"))
    fit = pd.concat([train, calib], ignore_index=True)
    X_fit = vec.transform(fit["cleaned_text"])
    X = vec.transform([prep.transform(t) for t in d.comment_text.astype(str)])
    y = d.label.to_numpy()
    preds = {"Majority class": np.full(len(y), "Normal"),
             "Logistic Regression": logreg().fit(X_fit, fit["label"]).predict(X),
             "Ensemble (proposed)": prod.predict(X),
             "Full system (model + rules)": np.array(
                 [v.label for v in get_pipeline().analyze_batch(d.comment_text.astype(str).tolist())])}
    out = {"n": len(y), "classes": d.label.value_counts().to_dict(),
           "removed_overlap_with_our_data": int(overlap.sum()), "models": {}}
    for name, p in preds.items():
        rep = classification_report(y, p, labels=["Normal", "Toxic"], output_dict=True, zero_division=0)
        out["models"][name] = {"accuracy": accuracy_score(y, p),
                               "macro_precision": (rep["Normal"]["precision"] + rep["Toxic"]["precision"]) / 2,
                               "macro_recall": (rep["Normal"]["recall"] + rep["Toxic"]["recall"]) / 2,
                               "macro_f1": (rep["Normal"]["f1-score"] + rep["Toxic"]["f1-score"]) / 2,
                               "toxic": rep["Toxic"], "normal": rep["Normal"],
                               "predicted_spam": int((p == "Spam").sum()),
                               "confusion": confusion_matrix(y, p, labels=LABELS).tolist()}
    def f1_two(yt, yp):
        vals = []
        for c in ("Normal", "Toxic"):
            tp = np.sum((yt == c) & (yp == c))
            vals.append(2 * tp / max(1, np.sum(yt == c) + np.sum(yp == c)))
        return float(np.mean(vals))

    rng = np.random.default_rng(SEED)
    boot = {name: [] for name in preds}
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        for name, p in preds.items():
            boot[name].append(f1_two(y[i], p[i]))
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    for name in preds:
        out["models"][name]["macro_f1_ci95"] = ci(boot[name])
    out["ensemble_minus_lr_macro_f1"] = {
        "point": out["models"]["Ensemble (proposed)"]["macro_f1"] - out["models"]["Logistic Regression"]["macro_f1"],
        "ci95": ci(np.array(boot["Ensemble (proposed)"]) - np.array(boot["Logistic Regression"]))}
    P = prod.predict_proba(X)[:, list(prod.classes_).index("Toxic")]
    out["toxic_roc_auc"] = roc_auc_score(y == "Toxic", P)
    out["toxic_pr_auc"] = average_precision_score(y == "Toxic", P)
    return out


# ---------------------------------------------------------------- 9. consistency and reliability
def consistency(train, test, calib):
    """The cached *_cleaned.csv files are older than the current preprocessor; measure the effect."""
    prep = TextPreprocessor(lemmatize=True, preserve_negations=True, resolve_veiled_toxicity=True)
    vec = joblib.load(os.path.join(ROOT, "models/tfidf_vectorizer.joblib"))
    prod = joblib.load(os.path.join(ROOT, "models/production_model.joblib"))
    fresh = [prep.transform(t) for t in test["text"].astype(str)]
    old = test["cleaned_text"].tolist()
    p_old = prod.predict(vec.transform(old))
    P = prod.predict_proba(vec.transform(fresh))
    p_new = prod.classes_[P.argmax(axis=1)]
    conf, ok = P.max(axis=1), p_new == test["label"].to_numpy()
    bins = []
    for lo, hi in ((0.0, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.01)):
        m = (conf >= lo) & (conf < hi)
        bins.append({"from": lo, "to": min(hi, 1.0), "n": int(m.sum()),
                     "mean_confidence": float(conf[m].mean()), "accuracy": float(ok[m].mean())})
    return {"test_rows_with_different_cleaned_text": int(sum(a != b for a, b in zip(fresh, old))),
            "predictions_changed": int((p_old != p_new).sum()),
            "macro_f1_cached": f1_score(test["label"], p_old, average="macro"),
            "macro_f1_fresh": f1_score(test["label"], p_new, average="macro"),
            "confidence_bins": bins}


# ---------------------------------------------------------------- figures
def figures(res):
    ink, body = "#15181F", "#4A4F5C"
    plt.rcParams.update({"font.size": 19, "axes.edgecolor": body, "axes.labelcolor": ink, "text.color": ink,
                         "xtick.color": body, "ytick.color": body, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
                         "lines.linewidth": 3, "lines.markersize": 7, "legend.frameon": False})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, name), dpi=150)
        plt.close(fig)

    def two(ax, df, x, tr, va, ylabel):
        ax.plot(df[x], df[tr], "o-", color="#2A7A6A", label="training")
        ax.plot(df[x], df[va], "s--", color="#C8432E", label="validation")
        ax.set_ylabel(ylabel)
        ax.legend()

    fig, ax = plt.subplots(2, 2, figsize=(15, 7))
    for row, (key, loss, title) in enumerate((("lr", "weighted log-loss", "Logistic Regression"),
                                              ("svm", "squared hinge", "Linear SVM"))):
        df = pd.DataFrame(res["curves"][key])
        two(ax[row][0], df, "iteration", "train_loss", "val_loss", loss)
        two(ax[row][1], df, "iteration", "train_macro_f1", "val_macro_f1", "macro-F1")
        ax[row][0].set_title(f"{title}: loss")
        ax[row][1].set_title(f"{title}: macro-F1")
        for a in ax[row]:
            a.set_xscale("log")
        if row:
            for a in ax[row]:
                a.set_xlabel("solver iteration (log scale)")
    save(fig, "loss_and_metric_curves.png")

    df = pd.DataFrame(res["learning_curve"])
    fig, ax = plt.subplots(figsize=(7, 5.4))
    two(ax, df, "n", "train_macro_f1", "val_macro_f1", "macro-F1")
    ax.set_xlabel("training messages")
    ax.set_title("Ensemble: learning curve")
    save(fig, "learning_curve.png")

    g = pd.DataFrame(res["cv"]["c_grid"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.4))
    for a, fam, used in ((ax[0], "LR", 2.0), (ax[1], "SVM", 1.0)):
        d = g[g.model == fam]
        two(a, d, "C", "train_macro_f1_mean", "val_macro_f1_mean", "macro-F1")
        a.axvline(used, color=body, linestyle=":", linewidth=2)
        a.set_xscale("log")
        a.set_xlabel(f"C   (dotted line: used, {used:g})")
        a.set_title({"LR": "Logistic Regression", "SVM": "Linear SVM"}[fam])
    save(fig, "validation_curve_C.png")


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    os.makedirs(OUT, exist_ok=True)
    train, test, calib, prep = load()
    path = os.path.join(OUT, "metrics.json")
    only = sys.argv[1:]
    res = json.load(open(path)) if only and os.path.exists(path) else {}
    res["data"] = {"train": len(train), "contrast_rows": len(calib), "test": len(test),
                   "train_classes": train.label.value_counts().to_dict(),
                   "test_classes": test.label.value_counts().to_dict()}
    steps = [("cv", lambda: cross_validation(train, calib)),
             ("curves", lambda: iteration_curves(train, calib)),
             ("learning_curve", lambda: learning_curve(train, calib)),
             ("test", lambda: test_report(train, test, calib)),
             ("leakage", lambda: leakage(train, test, calib)),
             ("config", lambda: configuration(train, test, calib)),
             ("data_card", lambda: data_card(train, test, calib)),
             ("external_test", lambda: external_test(train, test, calib)),
             ("consistency", lambda: consistency(train, test, calib))]
    for name, fn in steps:
        if only and name not in only:
            continue
        t = time.time()
        print(f"[{name}] ...", flush=True)
        res[name] = fn()
        print(f"[{name}] {time.time() - t:.0f}s", flush=True)
        with open(path, "w") as f:
            json.dump(res, f, indent=2, default=float)
    figures(res)
    print("written to", OUT)


if __name__ == "__main__":
    main()
