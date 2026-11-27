"""Compare the ML model alone vs the full hybrid pipeline on the held-out test set."""
import os, sys, json
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, classification_report
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.moderation import get_pipeline


def main(path="data/processed/test.csv", out="reports/pipeline_evaluation.json"):
    df = pd.read_csv(path)
    df["text"] = df["text"].fillna("").astype(str)
    pipe = get_pipeline()
    model_pred, full_pred = [], []
    texts = df["text"].tolist()
    for i in range(0, len(texts), 500):
        for v in pipe.analyze_batch(texts[i:i + 500]):
            mp = v.model_probabilities
            model_pred.append("Normal" if v.model_blind else max(mp, key=mp.get))
            full_pred.append(v.label)
    y = df["label"]
    res = {}
    for name, pred in (("model_only", model_pred), ("hybrid_pipeline", full_pred)):
        res[name] = {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
                     "per_class_f1": dict(zip(sorted(y.unique()), f1_score(y, pred, average=None, labels=sorted(y.unique()))))}
        print(f"== {name} ==\n{classification_report(y, pred, digits=4)}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
