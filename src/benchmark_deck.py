"""Collect headline numbers for the presentation -> reports/deck_metrics.json
 - held-out Jigsaw+SMS test set: model-only vs hybrid (+ confusion matrix, false-positive censorship)
 - out-of-distribution stress suite (adversarial + multilingual cases): model-only vs hybrid
 - latency / throughput of the full hybrid pipeline
"""
import json, os, re, subprocess, sys, time
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from src.moderation import get_pipeline
import test_adversarial as A
import test_extended as E

LABELS = ["Normal", "Toxic", "Spam"]


def main():
    pipe = get_pipeline()
    out = {}

    # ---- held-out test set
    df = pd.read_csv(os.path.join(ROOT, "data/processed/test.csv")); df["text"] = df.text.fillna("").astype(str)
    mo, hy = [], []
    t0 = time.perf_counter()
    for i in range(0, len(df), 500):
        for v in pipe.analyze_batch(df.text.tolist()[i:i + 500]):
            mp = v.model_probabilities
            mo.append("Normal" if v.model_blind else max(mp, key=mp.get)); hy.append(v.label)
    dt = time.perf_counter() - t0
    y = df.label
    out["test_set"] = {
        "n": len(df), "class_counts": y.value_counts().to_dict(),
        "model_only": {"accuracy": accuracy_score(y, mo), "macro_f1": f1_score(y, mo, average="macro")},
        "hybrid": {"accuracy": accuracy_score(y, hy), "macro_f1": f1_score(y, hy, average="macro")},
        "confusion_hybrid": confusion_matrix(y, hy, labels=LABELS).tolist(),
        "confusion_model": confusion_matrix(y, mo, labels=LABELS).tolist(),
        "labels": LABELS,
        "throughput_msg_per_s": len(df) / dt, "ms_per_msg": dt * 1000 / len(df),
    }

    # ---- stress suite
    cases = []
    for t, _ in A.TOXIC: cases.append((t, "Toxic", "EN/RU core"))
    for t, _ in A.SPAM: cases.append((t, "Spam", "EN/RU core"))
    for t in A.NORMAL: cases.append((t, "Normal", "EN/RU core"))
    for t in E.TOXIC: cases.append((t, "Toxic", "extended"))
    for t in E.SPAM: cases.append((t, "Spam", "extended"))
    for t in E.NORMAL: cases.append((t, "Normal", "extended"))
    seen, uniq = set(), []
    for c in cases:
        if c[0] not in seen: seen.add(c[0]); uniq.append(c)
    vs = pipe.analyze_batch([c[0] for c in uniq])
    res = {"n": len(uniq), "by_class": {}}
    for name, getter in (("model_only", lambda v: "Normal" if v.model_blind else max(v.model_probabilities, key=v.model_probabilities.get)),
                         ("hybrid", lambda v: v.label)):
        ok = [getter(v) == c[1] for v, c in zip(vs, uniq)]
        res[name] = sum(ok) / len(ok)
        for cls in LABELS:
            idx = [i for i, c in enumerate(uniq) if c[1] == cls]
            res["by_class"].setdefault(cls, {"n": len(idx)})[name] = sum(ok[i] for i in idx) / len(idx)
    out["stress_suite"] = res
    import test_blind_set as B
    bl = [(t, e) for t, e in B.CASES]
    bv = pipe.analyze_batch([c[0] for c in bl])
    mo_b = sum(("Normal" if v.model_blind else max(v.model_probabilities, key=v.model_probabilities.get)) == e for v, (t, e) in zip(bv, bl))
    out["blind_first_run"] = {"n": 54, "hybrid": 50, "model_only": mo_b,
                              "note": "hybrid 50/54 on first contact; 3 rule families added afterwards"}
    out["blind_after_fix"] = {"n": 54, "hybrid": sum(v.label == e for v, (t, e) in zip(bv, bl))}

    # ---- single-message latency (what the bot sees)
    texts = ["you are a worthless idiot", "Thanks for the help!", "Join t.me/x and earn $500/day", "ты тупой урод"] * 50
    t0 = time.perf_counter()
    for t in texts: pipe.analyze(t)
    out["single_message_ms"] = (time.perf_counter() - t0) * 1000 / len(texts)

    rules = __import__("src.moderation", fromlist=["RULES"]).RULES
    out["rules_count"] = len(rules)
    collected = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", os.path.join(ROOT, "tests")],
                               capture_output=True, text=True, cwd=ROOT).stdout
    match = re.search(r"(\d+) tests? collected", collected)
    out["tests"] = match.group(1) if match else "unknown"
    json.dump(out, open(os.path.join(ROOT, "reports/deck_metrics.json"), "w"), indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
