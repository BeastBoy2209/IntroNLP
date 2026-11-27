# Moderation Studio — Anti-Toxic & Anti-Spam System

Content moderation for chats and communities. Every message is classified as **Normal / Toxic / Spam**, the verdict is explained, and an action is chosen: allow, send to review, delete or escalate.
Available as a **REST API**, a **web UI** and a **Telegram group bot**.

> Course project · Introduction to NLP · Timur Kharitonov, Danial Kairov

## Task

| | |
|---|---|
| Input | one chat message as text (the API also accepts up to 5 earlier messages as context) |
| Output | label **Normal / Toxic / Spam**, class scores, categories, reasons, highlighted spans, action |
| Learned model | TF-IDF (1–3-grams) + soft-voting ensemble of Logistic Regression and calibrated Linear SVM |
| Full system | the model plus text normalization, 85 regex rules and context guards |
| Training languages | English only. Rules add coverage for Russian, Ukrainian, Spanish, German and French |
| Main metric | macro-F1 (the classes are imbalanced); accuracy and per-class precision / recall / F1 are also reported |
| Success criterion | beat the majority-class baseline, at least match Logistic Regression, and report whether the difference is significant |

## Results at a glance

| Evaluation (macro-F1) | Majority class | Logistic Regression | Ensemble (model) | Full system |
|---|---|---|---|---|
| 5-fold CV on train (3 classes) | 0.275 | 0.897 ± 0.008 | **0.905 ± 0.006** | not measured |
| Held-out test, N = 11 376 (3 classes) | 0.275 | 0.920 | 0.923 | 0.909 |
| Official Jigsaw test, N = 63 978 (2 classes) | 0.474 | 0.754 | 0.768 | 0.747 |

The ensemble is **not significantly better than Logistic Regression** on our own test split, and performance drops clearly on the external test. Details are in [Evaluation](#evaluation).

---

## Setup

Tested on Python 3.13.2 (macOS, Apple M3, CPU only).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-runtime.txt pytest
```

`make install` does the same. `requirements-runtime.txt` alone is enough to run the product and the tests; `src/experiments.py` and the training scripts also need `requirements.txt` (plots, Kaggle download).

Versions used for the reported results (the requirement files set minimum versions only):

| Package | Version | Package | Version |
|---|---|---|---|
| numpy | 2.5.3 | fastapi | 0.162.0 |
| pandas | 3.0.6 | uvicorn | 0.54.0 |
| scipy | 1.18.1 | pydantic | 2.14.2 |
| scikit-learn | 1.9.1 | httpx | 0.28.1 |
| joblib | 1.6.0 | streamlit | 1.67.0 |
| nltk | 3.10.3 | python-telegram-bot | 22.8 |
| matplotlib | 3.11.2 | pytest | 9.2.0 |

Trained model files are in `models/` and NLTK resources are in `nltk_data/`, so nothing has to be trained or downloaded to run the system.

---

## Inference

```bash
python src/demo.py
```

Runs four prepared examples, then waits for your own text. Each step is printed: raw text, normalized text, tokens, TF-IDF features, both classifiers, ensemble, rules, final label and action. For a single message use `python src/demo.py "your text"`.

### Applications

```bash
make ui          # web UI    http://localhost:8501
make api         # REST API  http://localhost:8000/docs
make simulate    # Telegram scenario in the terminal, no token needed
make test        # 141 tests
```

### Docker

```bash
cp .env.example .env                          # add TELEGRAM_BOT_TOKEN if you want the bot
docker compose up -d --build                  # API :8000 + UI :8501
docker compose --profile bot up -d --build    # + Telegram bot
```

### REST API

`GET /health` · `POST /predict` · `POST /predict/batch` (≤ 100 messages) · `POST /moderate` · interactive docs at `/docs`.

```bash
curl -s localhost:8000/moderate -H 'content-type: application/json' \
  -d '{"text":"you are a worthless idiot","threshold":0.8,"context":[]}'
```

Response (abridged: the real one has more fields and lists every matched rule):

```json
{
  "label": "Toxic", "confidence": 0.9991, "action": "DELETE", "severity": "high",
  "categories": ["insult"], "language": "en", "flags": [],
  "probabilities": {"Toxic": 0.9991, "Spam": 0.0009, "Normal": 0.0},
  "reasons": ["Personal insult directed at someone"],
  "evidence": [{"rule": "insult_directed_en", "text": "you are a worthless", "start": 0, "end": 19, "weight": 0.9}],
  "top_tokens": [{"token": "idiot", "weight": 3.635}, {"token": "you", "weight": 0.682}, {"token": "worthless", "weight": 0.609}]
}
```

`context` takes earlier messages of the same author (≤ 5) to catch insults split over several messages.

---

## Telegram bot

1. In Telegram open **@BotFather** → `/newbot` → copy the token.
2. `cp .env.example .env` and set `TELEGRAM_BOT_TOKEN`.
3. In BotFather: `/setprivacy` → your bot → **Disable** (so the bot can read group messages).
4. Run `make bot` (or the Docker `bot` profile).
5. Add the bot to your group and make it an admin with *Delete messages* and *Restrict/Ban users*.

Group admins are never moderated; edits and photo captions are checked, messages from other bots are skipped.

Threshold, lexicon and strikes are shared by all chats. Set `ADMIN_USER_IDS` in `.env` to your numeric Telegram id so that only you can change them; if it is empty, any group admin can (never a private-chat user).

| Command | Who | What |
|---|---|---|
| `/start`, `/help` | everyone | intro, rules, strike policy |
| `/status`, `/stats` | everyone | engine health, counters |
| `/test <text>` | everyone | classify without penalty (shows categories and reasons) |
| `/set_threshold 0.5–0.99` | admins | removal threshold τ |
| `/ban_word <term>` | admins | add new slang immediately, no retraining |
| `/allow_word <term>` | admins | whitelist a term (brand names, reclaimed words) |
| `/reset_strikes <id>` or as a reply | admins | pardon a user |

**Policy.** Toxic ≥ τ → delete + strike (1: warning · 2: 10-minute mute · 3: ban). Spam ≥ τ → delete. Threats, hate and self-harm incitement are removed regardless of τ. Self-harm *risk* ("I want to kill myself") is never punished: the bot replies with a supportive message and privately alerts the chat admins who have pressed /start. Repeat offenders face a stricter τ (−0.10 per strike).

### Teaching new slang

Added terms are saved to `data/custom_lexicon.json` (created on first use, not in the repository) and applied without a restart. Ways to add them: web UI → **About → Teach the engine new slang**, Telegram → `/ban_word`, `/allow_word`, or in code `get_pipeline().add_custom_term("term", "Toxic", 0.85)`.

---

## How it works

```
 message ─► 1 Normalize ─► 2 Preprocess ─► TF-IDF ─► LR + calibrated SVM ─┐
                 │                                                        ├─► 5 Combine ─► 6 Policy
                 ├─► 3 Rules (85 regex detectors) ────────────────────────┤   (noisy-OR)   ALLOW / REVIEW /
                 └─► 4 Context guards ────────────────────────────────────┘                DELETE / ESCALATE
```

1. **Normalization** (prediction only): Unicode NFKC, hidden characters, look-alike Cyrillic/Greek letters inside Latin words (`fuсk`), leetspeak (`st00pid`), spaced letters (`f u c k`), bare links (`t.me/x`, `bit.ly/y`).
2. **Preprocessing and model** (training and prediction): cleaning, contractions, negations kept, "not smart enough"-style phrases bound into single tokens, lemmatization; TF-IDF with 1–3-grams, 50 000 features, sublinear TF; the two classifiers' probabilities are averaged. If a text has no usable vocabulary (for example Russian), the model is ignored.
3. **Rules**: 85 weighted regex detectors (64 Toxic, 19 Spam, 2 flag-only; 33 marked severe): threats, self-harm incitement and risk, identity hate and dog-whistles, sexual harassment, doxxing, phishing, scams, spam, sarcasm cues, algospeak (`unalive`).
4. **Context guards**: "you are **not** stupid", "don't call people idiots", "you're a genius!", "I hate this bug" are not toxic. A guard covers only its own fragment: "you are not stupid, you are a worthless idiot" is still Toxic.
5. **Combination**: model and rule evidence are merged by noisy-OR into class scores. The merged scores are not probability-calibrated.
6. **Policy**: the verdict is mapped to an action.

---

## Data

| Source | Used for | Rows used | Licence |
|---|---|---|---|
| [Jigsaw Toxic Comment Classification](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) (159 571 Wikipedia talk-page comments) | Normal / Toxic. Toxic = any of toxic, severe_toxic, obscene, threat, insult, identity_hate | 40 000 Normal (sampled) + 16 225 Toxic (all) | labels CC0, comment text CC BY-SA 3.0 |
| [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) (5 572 messages) | Spam | 653 unique spam messages (of 747) | CC BY 4.0 |

56 878 messages in total, stratified 80/20 split, seed 42. Median length 32 words, 95th percentile 219.

| Split | Normal | Toxic | Spam | Total |
|---|---|---|---|---|
| Train | 32 000 | 12 980 | 522 | 45 502 |
| Test | 8 000 | 3 245 | 131 | 11 376 |

Training also uses 37 hand-written contrast sentences (veiled insults vs. harmless negations and similar), each repeated 8 times: 45 798 training rows.

Spam comes only from SMS and toxic text only from Wikipedia, so the model can partly learn the source style instead of the class.

---

## Training

The raw and processed data are already in `data/`. To download the raw files again (needs Kaggle credentials):

```bash
python src/download_data.py
```

Rebuild the split, features and models. **This overwrites files in `data/processed/`, `models/` and `reports/`.**

```bash
python src/dataset.py && python src/run_preprocessing.py && python src/train_baseline.py && python src/model_comparison.py
```

| Script | Step |
|---|---|
| `src/dataset.py` | merge both sources, de-duplicate, split |
| `src/run_preprocessing.py` | write the cleaned train and test files |
| `src/train_baseline.py` | fit the TF-IDF vectorizer and the Logistic Regression baseline |
| `src/model_comparison.py` | train six candidates and save the ensemble as the production model |

Keep this order: `model_comparison.py` reuses `models/tfidf_vectorizer.joblib` if the file exists, so skipping `train_baseline.py` keeps the old vocabulary. The script also saves the ensemble by design (it does not pick the winner automatically).

| Configuration | Value |
|---|---|
| Logistic Regression | lbfgs, L2, C = 2, class-weighted, 72 iterations |
| Linear SVM | squared hinge, L2, C = 1, Platt calibration with 3 folds |
| Parameters | 600 030 in total |
| Model files | vectorizer 2.1 MB, ensemble 4.8 MB |
| Training cost | TF-IDF fit 5.5 s, ensemble fit 2.3 s, peak memory 605 MB, no GPU |
| Full-pipeline speed | median 2.0 ms, 95th percentile 8.7 ms per message; 476 messages/s in batch |

---

## Evaluation

```bash
python src/experiments.py
```

Takes about 8–10 minutes and writes only to [`reports/defense/`](reports/defense); `models/` and `data/` are not changed. Single steps can be run by name: `cv`, `curves`, `learning_curve`, `test`, `leakage`, `config`, `data_card`, `external_test`, `consistency`. All numbers below come from [`reports/defense/metrics.json`](reports/defense/metrics.json).

### Protocol

* **Model comparison:** stratified 5-fold cross-validation on the training split; TF-IDF refitted in every fold, contrast sentences only in the fitting folds.
* **Held-out test:** 20 % split (seed 42), 95 % bootstrap confidence intervals.
* **External test:** the official Jigsaw test set (labelled rows only), never used during development. It has no Spam class, so macro-F1 is averaged over Normal and Toxic.
* **History:** the ensemble was first chosen in week 9 by comparing models on the test split. Cross-validation was added afterwards to re-check that choice without the test data, so the test numbers are not a completely untouched estimate. The external test is.

### Model selection: 5-fold CV

| Model | Accuracy | Macro-F1 | Toxic F1 | Spam F1 |
|---|---|---|---|---|
| **Ensemble (LR + calibrated SVM)** | 0.923 | **0.905 ± 0.006** | 0.865 | 0.903 |
| Linear SVM | 0.921 | 0.903 ± 0.008 | 0.861 | 0.903 |
| Calibrated Linear SVM | 0.922 | 0.900 ± 0.008 | 0.861 | 0.894 |
| Logistic Regression | 0.919 | 0.897 ± 0.008 | 0.864 | 0.884 |
| Multinomial NB | 0.902 | 0.870 ± 0.012 | 0.827 | 0.850 |
| Complement NB | 0.893 | 0.850 ± 0.007 | 0.827 | 0.800 |
| Majority class | 0.703 | 0.275 | 0.000 | 0.000 |

The ensemble beats Logistic Regression in 5 of 5 folds. Its lead over Linear SVM is within the fold-to-fold variation.

The `C` values were fixed in advance, not tuned. A grid run afterwards found slightly better ones: C = 4 for LR (0.901 vs 0.897) and C = 0.5 for the SVM (0.906 vs 0.903).

### Held-out test (N = 11 376)

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 (95 % CI) |
|---|---|---|---|---|
| Majority class | 0.703 | 0.234 | 0.333 | 0.275 (0.273–0.277) |
| Logistic Regression | 0.924 | 0.921 | 0.920 | 0.920 (0.909–0.930) |
| Ensemble | 0.927 | 0.938 | 0.909 | 0.923 (0.911–0.932) |
| Full system | 0.924 | 0.902 | 0.915 | 0.909 (0.895–0.920) |

Ensemble minus Logistic Regression: +0.002 (95 % CI −0.005 to +0.010), **not significant**.

Ensemble per class:

| Class | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Normal | 0.940 | 0.957 | 0.949 | 0.973 | 0.987 |
| Toxic | 0.890 | 0.853 | 0.871 | 0.973 | 0.946 |
| Spam | 0.984 | 0.916 | 0.949 | 0.999 | 0.980 |

| Ensemble: true ↓ / predicted → | Normal | Toxic | Spam |
|---|---|---|---|
| Normal | 7658 | 341 | 1 |
| Toxic | 476 | 2768 | 1 |
| Spam | 9 | 2 | 120 |

### External test: official Jigsaw test set (N = 63 978; 57 735 Normal, 6 243 Toxic)

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 (95 % CI) |
|---|---|---|---|---|
| Majority class | 0.902 | 0.451 | 0.500 | 0.474 (0.474–0.475) |
| Logistic Regression | 0.872 | 0.709 | 0.893 | 0.754 (0.750–0.759) |
| Ensemble | 0.884 | 0.721 | 0.894 | 0.768 (0.764–0.773) |
| Full system | 0.865 | 0.704 | 0.891 | 0.747 (0.742–0.752) |

Here the ensemble's lead over Logistic Regression is significant (+0.014, 95 % CI 0.013–0.015). For the ensemble, Toxic precision is only 0.45 at recall 0.91 (ROC-AUC 0.958, PR-AUC 0.747), and 11.8 % of normal comments are classified as Toxic, compared with 4.3 % on our own test. Accuracy is below the majority baseline, which is why macro-F1 is the main metric.

### Plots

![Training loss and macro-F1 by solver iteration](reports/defense/loss_and_metric_curves.png)

![Macro-F1 against training set size](reports/defense/learning_curve.png)

![Macro-F1 against the regularization parameter C](reports/defense/validation_curve_C.png)

* Loss and metric curves are measured on CV fold 1. Logistic Regression validation loss is lowest at iteration 20 (0.257) and ends at 0.267.
* With 10 % → 100 % of the training data, validation macro-F1 rises from 0.842 to 0.905 while training macro-F1 falls from 0.995 to 0.977.

The images in `reports/figures/` are older weekly deliverables and are not the source of the numbers above.

### Leakage check

No raw message appears in both train and test. After preprocessing 137 test messages (1.2 %) are identical to a training message, and 691 (6.1 %) have TF-IDF cosine similarity ≥ 0.9 with one. Without those 691, ensemble macro-F1 is 0.913 instead of 0.923.

### Rules vs. model on hand-written sets

| Set | Model only | Full system | How to read it |
|---|---|---|---|
| Stress suite (80) | 47.5 % | 100 % | in-sample: the rules were written against it |
| "Blind" set (54) | 59.3 % | 98.1 % (53/54) | first run was 50/54 (recorded by hand); rules were then added for the misses, so 53/54 is in-sample too |

These sets show which cases the rules cover; they are not an unbiased quality estimate. On both English test sets above, adding the rules **lowers** macro-F1 (on our own test mainly through Spam precision, 0.98 → 0.90). Non-English quality has no benchmark-scale evaluation: **not measured**.

`make eval` re-runs the pipeline evaluation (`reports/pipeline_evaluation.json`).

---

## Project layout

```
src/
  download_data.py, dataset.py, run_preprocessing.py   data
  preprocessing.py, features.py                        text cleaning, TF-IDF, contrast sentences
  train_baseline.py, model_comparison.py               training
  experiments.py                                       evaluation reported above
  evaluate_pipeline.py, benchmark_deck.py              full-system checks
  eda.py, evaluation.py                                earlier weekly analyses
  demo.py                                              step-by-step inference demo
  moderation.py, lexicons.py                           hybrid engine: normalization, rules, guards, policy
  api.py, app.py, telegram_bot.py                      REST API, web UI, bot
data/            raw and processed datasets
models/          vectorizer, baseline, production ensemble, metadata
nltk_data/       NLTK resources used by preprocessing
reports/         defense/ (current results), figures/ and CSV files (earlier weeks)
notebooks/       weekly notebooks
tests/           141 tests: API, bot, adversarial, multilingual, blind set, packaging, regressions
docs/            earlier presentation and screenshots
DOCUMENTATION.md technical documentation
```

---

## Known limits

* **Domain shift:** the model is trained on Wikipedia comments and SMS; expect many false alarms on other text (see the external test).
* **Sarcasm** is caught only through explicit cues.
* **Context** is limited to a few earlier messages of the same author, not the whole thread or the reply target.
* **Other languages** are covered by compact rule lexicons that native speakers have not reviewed; unsupported text is flagged for review in the API and UI. Kazakh is not covered.
* **New slang and dog-whistles** are missed until a moderator adds them.
* **Bias:** the model inherits Jigsaw's biases around identity terms and dialect; no bias audit has been done. An e-mail address or link in an ordinary message can look like spam. Keep a human in the loop for reviews and bans.

## Roadmap

Fine-tuned multilingual transformer · reply-thread context · retraining from moderator feedback · review-queue dashboard · bias audit across identity terms.

## License and credits

Academic project. Datasets: Jigsaw / Conversation AI (Kaggle) and the UCI SMS Spam Collection, under the licences listed in [Data](#data).
