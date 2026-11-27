"""
Live demonstration: shows every step from raw text to prediction.

Usage:  python src/demo.py                      prepared examples, then interactive input
        python src/demo.py "your text here"     one message
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.moderation import decide_action, get_pipeline

EXAMPLES = [
    "You are not smart enough to understand this",
    "Congratulations! You won a free prize, text WIN to 80082 now",
    "Thanks for fixing the references in this article",
    "y0u are an 1d10t",
]


def show(pipe, text):
    v = pipe.analyze(text)
    print("\n" + "=" * 78)
    print("0. Raw text      :", text)
    print("1. Normalised    :", v.normalized_text)
    print("2. Tokens        :", v.cleaned_text.split())
    row = pipe.vectorizer.transform([v.cleaned_text])
    if row.nnz == 0:
        print("3. TF-IDF vector : empty (no word is in the vocabulary): the model is not used")
    else:
        names = pipe.vectorizer.get_feature_names_out()
        top = sorted(zip(row.indices, row.data), key=lambda p: -p[1])
        print(f"3. TF-IDF vector : 1 x {row.shape[1]}, {row.nnz} non-zero. Largest values:")
        for i, x in top[:6]:
            print(f"     id {i:>6}  {names[i]:<28} {x:.3f}")
        classes = list(pipe.model.classes_)
        fmt = lambda p: "  ".join(f"{c} {x:.3f}" for c, x in zip(classes, p))
        print("4. Forward pass")
        for name, model in pipe.model.named_estimators_.items():
            label = {"lr": "Logistic Regression", "svm": "Calibrated SVM     "}[name]
            print(f"     {label}: {fmt(model.predict_proba(row)[0])}")
        p = pipe.model.predict_proba(row)[0]
        print(f"     Ensemble (mean)    : {fmt(p)}")
        print(f"5. MODEL         : {classes[p.argmax()]}  (confidence {p.max():.3f})")
    rules = ", ".join(sorted({e["rule"] for e in v.evidence})) or "none"
    print(f"6. Rules fired   : {rules}")
    print(f"7. FULL SYSTEM   : {v.label}  (score {v.confidence:.3f}), action {decide_action(v)[0]}")


def main():
    pipe = get_pipeline()
    if len(sys.argv) > 1:
        show(pipe, " ".join(sys.argv[1:]))
        return
    for text in EXAMPLES:
        show(pipe, text)
    print("\nType any English message (empty line to quit).")
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        show(pipe, text)


if __name__ == "__main__":
    main()
