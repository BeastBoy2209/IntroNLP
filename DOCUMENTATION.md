# Moderation Studio: Technical Documentation

Real-time message moderation: classes **Normal / Toxic / Spam**, an explanation of each decision, and an action.
Interfaces: REST API, web UI, Telegram bot. All three use one engine, `src/moderation.py`.
Course: Introduction to NLP. Authors: Timur Kharitonov, Danial Kairov.
Figures were checked against the repository code and artifacts on 27 November 2026.

## Contents

Required sections:

1. [Pipeline Diagram](#1-pipeline-diagram)
2. [Dataset Card](#2-dataset-card)
3. [Model Config](#3-model-config)
4. [Tokenizer Config](#4-tokenizer-config)
5. [Preprocessing Config](#5-preprocessing-config)
6. [Training Instructions](#6-training-instructions)
7. [Evaluation Instructions](#7-evaluation-instructions)
8. [Dependencies](#8-dependencies)
9. [Reproducibility](#9-reproducibility)
10. [API Documentation](#10-api-documentation)
11. [Checkpoint Loading](#11-checkpoint-loading)
12. [External Dependencies](#12-external-dependencies)

Additional sections:

13. [Hybrid Engine](#13-hybrid-engine)
14. [Web UI](#14-web-ui)
15. [Telegram Bot](#15-telegram-bot)
16. [Tests](#16-tests)
17. [Docker](#17-docker)
18. [Security and Privacy](#18-security-and-privacy)
19. [Known Defects and Limitations](#19-known-defects-and-limitations)
20. [Troubleshooting](#20-troubleshooting)
21. [Extending the System](#21-extending-the-system)
22. [Repository Layout](#22-repository-layout)

### Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements-runtime.txt pytest
```

```bash
make ui
```

Trained models are in the repository; training is not needed to run the product.

---

## 1. Pipeline Diagram

### 1.1 Offline: data and training

```
Kaggle: Jigsaw train.csv (159,571)      Kaggle: SMS Spam Collection (5,572)
          │  any of 6 flags → Toxic                │  keep "spam" rows only
          │  else → Normal, sampled to 40,000      │
          └──────────────────┬─────────────────────┘
                             ▼  src/dataset.py: drop empty/duplicates, stratified 80/20
            data/processed/train.csv (45,502)   test.csv (11,376)
                             ▼  src/run_preprocessing.py (TextPreprocessor)
            train_cleaned.csv                   test_cleaned.csv
                             │  + 296 contrast rows (train only)
                             ▼  src/train_baseline.py
            TfidfVectorizer.fit ──► models/tfidf_vectorizer.joblib
                             │      models/baseline_logreg.joblib
                             ▼  src/model_comparison.py (6 candidates, scored on test)
                    models/production_model.joblib + production_metadata.json
```

### 1.2 Online: inference

```
text (≤ 10,000 chars) + optional previous messages
  │
  ▼
normalize_text ─┬─► TextPreprocessor ─► TF-IDF (50,000) ─┬─► LogisticRegression ──┐
                │                                         └─► Calibrated SVM ────┤ mean
                │                                                                ▼
                ├─► detect_language ──► model "blind"? ──► prior replaces P_model
                ├─► 85 regex rules + custom lexicon ─► dedupe ─┐
                └─► context guards + structural signals ───────┤
                                                               ▼
                                noisy-OR fusion ─► Verdict ─► decide_action(τ)
                                                               │
                              ALLOW / REVIEW / DELETE / ESCALATE
                                                               │
                         REST API  ·  Streamlit UI  ·  Telegram bot
```

Why hybrid: the training data (Wikipedia comments and SMS) is English and has few threats, phishing, link spam or other languages. The model supplies statistics for English text; rules cover the remaining categories and explain decisions; guards reduce false positives.

### 1.3 Modules

| Module | Role |
|---|---|
| `src/download_data.py`, `dataset.py`, `run_preprocessing.py` | download, merge and split, clean |
| `src/preprocessing.py` | NLP preprocessing for the model |
| `src/features.py` | TF-IDF builder and contrast sentences |
| `src/train_baseline.py`, `model_comparison.py` | training and model selection |
| `src/moderation.py` | normalisation, language, rules, guards, fusion, policy |
| `src/lexicons.py` | sarcasm, dog whistles, algospeak, emoji, UK/ES/DE/FR rules |
| `src/eda.py`, `evaluation.py`, `evaluate_pipeline.py`, `benchmark_deck.py` | analysis and metrics |
| `src/experiments.py`, `src/demo.py` | cross-validation and extended evaluation; step-by-step trace |
| `src/api.py`, `app.py`, `telegram_bot.py` | interfaces |

---

## 2. Dataset Card

### 2.1 Sources

| Dataset | Kaggle id used by the code | Raw rows | Role |
|---|---|---|---|
| [Jigsaw Toxic Comment Classification](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) (Wikipedia talk page comments) | `julian3833/jigsaw-toxic-comment-classification-challenge` | `train.csv`: 159,571 | Normal, Toxic |
| [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) (UCI) | `uciml/sms-spam-collection-dataset` | 5,572 (ham 4,825, spam 747) | Spam only |

Licence terms are those on the dataset pages. Language: English. Domain: Wikipedia discussions and SMS.

Jigsaw labels are multi-label; positives in `train.csv`: `toxic` 15,294, `severe_toxic` 1,595, `obscene` 8,449, `threat` 478, `insult` 7,877, `identity_hate` 1,405.

### 2.2 Classes

| Class | Definition | Source |
|---|---|---|
| Toxic | at least one of the six Jigsaw flags equals 1 | Jigsaw |
| Normal | all six flags equal 0 | Jigsaw |
| Spam | SMS rows with `v1 == "spam"` (text in `v2`, latin-1) | SMS |

### 2.3 Construction (`src/dataset.py`)

1. Toxic: 16,225 rows. The remaining 143,346 are Normal.
2. Normal is downsampled to 40,000 (`random_state=42`). The Toxic limit of 40,000 is never reached.
3. SMS ham is discarded.
4. Concatenate; drop empty and exact duplicate texts (spam 747 → 653 unique). Total **56,878**.
5. Stratified 80/20 split, `random_state=42`.

### 2.4 Splits

| Split | Normal | Toxic | Spam | Total |
|---|---|---|---|---|
| train | 32,000 | 12,980 | 522 | 45,502 |
| contrast rows (added to train at fit time) | 160 | 136 | 0 | 296 |
| **fitted on** | 32,160 | 13,116 | 522 | **45,798** |
| test (held out from fitting) | 8,000 | 3,245 | 131 | 11,376 |

There is no separate validation split. Model selection used the test split; 5-fold cross-validation on train was added afterwards (7.3).

**External test set:** official Jigsaw `test.csv` + `test_labels.csv`, rows labelled `-1` removed: 63,978 (Normal 57,735, Toxic 6,243), no Spam class, no exact raw-text overlap with train or test. Used only by `src/experiments.py`.

### 2.5 Contrast sentences (`features.py`)

Veiled insults are rare in Wikipedia data, so hand-written sentences are added to train, each repeated 8 times (to pass `min_df` and gain weight):

* 17 Toxic, e.g. "you are not smart enough to participate here", "you have a room temperature iq and zero logic".
* 20 Normal: neutral negations ("this article is not long enough…"), antithesis ("u are not smart u are genius"), praise ("your iq is high…").

### 2.6 Files

| File | Columns |
|---|---|
| `data/raw/train.csv` | `id, comment_text`, 6 flags |
| `data/raw/spam_spam.csv` | `v1, v2, …` |
| `data/raw/test.csv`, `test_labels.csv` | official Jigsaw test |
| `data/processed/{train,test}.csv` | `text, label` |
| `data/processed/{train,test}_cleaned.csv` | `text, label, cleaned_text` (empty result stored as `<EMPTY>`, 19 train rows) |
| `data/custom_lexicon.json` | moderator lexicon, not training data (13.9) |

### 2.7 Statistics (train, `src/eda.py`)

| Class | Words: mean / median / max | Characters: mean / median / max |
|---|---|---|
| Normal | 68.0 / 37 / 1000 | 398.9 / 214 / 5000 |
| Toxic | 53.1 / 23 / 1411 | 304.9 / 129 / 5000 |
| Spam | 23.8 / 25 / 35 | 138.1 / 149 / 224 |

All 56,878 rows: median 32 words, 95th percentile 219. Figures: `reports/figures/`.

### 2.8 Biases and leakage

* Spam is about 1.1 % of the data and comes from a different domain, so the model partly recognises the source rather than the content.
* Jigsaw annotations are known to carry bias around identity terms and dialects. This project has not audited it.
* Leakage check: 0 identical raw texts between train and test; 137 test rows become identical to a train row after preprocessing; 691 test rows have TF-IDF cosine ≥ 0.9 with some train row. Macro F1 without those 691 rows: 0.9129 (all rows: 0.9228).

---

## 3. Model Config

Production model: `VotingClassifier(voting='soft')` over two linear models, equal weights.

```
VotingClassifier(voting="soft", weights=None)
├── "lr":  LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=42)
└── "svm": CalibratedClassifierCV(method="sigmoid", cv=3, ensemble="auto")
           └── LinearSVC(C=1.0, class_weight="balanced", random_state=42)
```

| Parameter | LogisticRegression | LinearSVC |
|---|---|---|
| C | 2.0 | 1.0 |
| penalty | L2 (library default) | l2 |
| loss | multinomial cross-entropy | squared_hinge |
| solver / dual | lbfgs | dual="auto" |
| multi-class | multinomial | one-vs-rest |
| class_weight | balanced | balanced |
| tol / max_iter | 1e-4 / 1000 | 1e-4 / 1000 |
| fit_intercept | True | True |
| random_state | 42 | 42 |
| iterations used | 72 | 563 / 577 / 570 per calibration fold |
| parameters | 150,003 | 3 × 150,003 + 18 calibration |

| Item | Value |
|---|---|
| Classes (order of `predict_proba`) | `Normal, Spam, Toxic` |
| Input | sparse TF-IDF, 50,000 features |
| Class weights `N / (3·n_c)` | Normal ≈ 0.475, Toxic ≈ 1.164, Spam ≈ 29.2 |
| Total parameters | 600,030 |
| Training matrix | 45,798 × 50,000, 1,646,329 non-zeros (35.9 per message) |
| Metadata | `models/production_metadata.json` (trained 2026-11-16) |

**Mathematics**

* Logistic regression: L2-regularised softmax regression.
* LinearSVC has no probabilities. Platt scaling: `P = 1 / (1 + exp(A·f(x) + B))`, A and B fitted on the held-out fold. Three folds give three calibrated copies whose outputs are averaged and normalised over classes.
* Soft voting: `P = (P_LR + P_SVM) / 2`.

**Hyperparameters were not tuned.** `C` values are fixed in code. The later 5-fold grid prefers other values (LR: C=4 gives macro F1 0.9013 against 0.8968 for C=2; SVM: C=0.5 gives 0.9056 against 0.9033 for C=1). The production model was not changed.

Engine-level settings (not learned): decision threshold τ = 0.8, blind-model prior `Normal 0.80, Toxic 0.13, Spam 0.07`, rule weights (13.3), guard multipliers (13.4).

**Largest LR weights**

| Class | Tokens |
|---|---|
| Toxic | fuck 11.46, fucking 9.22, stupid 8.87, shit 8.63, idiot 8.48, suck 7.22, as 7.09, bullshit 6.58 |
| Spam | txt 7.42, call 7.32, free 5.50, text 4.96, send 4.88, sm 4.74, mobile 4.59, tone 4.35 |
| Normal | not 3.46, article 3.21, talk 3.16, thanks 3.01, source 2.69, thank 2.51, redirect 2.38 |

---

## 4. Tokenizer Config

There is no neural or subword tokenizer. Tokenisation is a regular expression; features come from a word-level `TfidfVectorizer` (`build_tfidf_vectorizer`, `src/features.py`).

**Token pattern** (preprocessor and vectorizer): `\b[a-zA-Z_]{2,}\b`. Digits, one-letter words and non-Latin words are dropped; `_` keeps compound markers such as `not_smart`.

| Vectorizer parameter | Value |
|---|---|
| analyzer | `word` |
| ngram_range | (1, 3) |
| max_features | 50,000 |
| min_df | 2 |
| max_df | 0.95 |
| sublinear_tf | True (tf → 1 + ln tf) |
| use_idf / smooth_idf | True / True (idf = ln((1+n)/(1+df)) + 1) |
| norm | l2 |
| binary | False |
| lowercase | True |
| stop_words | None (removed earlier by the preprocessor) |
| strip_accents | None |
| token_pattern | `\b[a-zA-Z_]{2,}\b` |
| encoding / decode_error | utf-8 / strict |
| dtype | float64 |

Fitted vocabulary: 50,000 = 15,510 unigrams + 26,482 bigrams + 8,008 trigrams. Out-of-vocabulary n-grams are ignored. A message with no known feature makes the model "blind" (13.2).

---

## 5. Preprocessing Config

Used identically in training and inference:

```python
TextPreprocessor(lemmatize=True, preserve_negations=True, resolve_veiled_toxicity=True)
```

| Flag | Value |
|---|---|
| lower | True |
| expand_contractions | True |
| remove_html | True |
| replace_urls / url_token | True / `" <URL> "` |
| normalize_elongations | True |
| demask_obfuscation | True |
| resolve_veiled_toxicity | True |
| remove_punctuation | True |
| remove_stopwords | True |
| preserve_negations | True |
| lemmatize | **True** (class default is False) |
| stem | False |

Order of operations:

| # | Step | Details |
|---|---|---|
| 1 | HTML | unescape, remove `<.*?>` |
| 2 | URLs | `https?://…`, `www.…` → `<URL>` (final token `url`) |
| 3 | De-obfuscation | 9 regexes: `f**k`, `sh!t`, `b1tch`, `a$$`, `st00pid`, `id10t`, `m0ron`, `d*mb`, `r3t4rd` |
| 4 | Contractions and slang | 66-entry map: `don't → do not`, `u → you`, `pls → please` |
| 5 | Lowercase | |
| 6 | Elongations | 3+ identical characters → 2 (`sooooo → soo`) |
| 7 | Punctuation, whitespace | removed, collapsed |
| 8 | Tokenisation | pattern from section 4 |
| 9 | Stop words | NLTK English minus 43 protected words: negations (`not, no, never…`), degree words (`enough, very, too, hardly, barely, less…`), `you, your, yours, yourself, yourselves`. A built-in fallback list is used if NLTK data is missing |
| 10 | Lemmatisation | WordNet, noun mode |
| 11 | Veiled-toxicity markers | below |

### Veiled toxicity (litotes and antithesis)

"You are **not smart** enough" contains no abusive word, and the unigram `smart` pulls toward Normal. Compound tokens give TF-IDF separate features.

| Condition | Tokens added |
|---|---|
| Praise of intellect (`high IQ`, `IQ is very high`; 3 regexes) | `high_iq`, `cognitive_praise` |
| Negation (`not, never, hardly, lack…`) followed within 3 tokens by a positive trait (34 words: `smart, bright, logic, sense, iq…`) | `not_<trait>`; also `not_<trait>_enough` if `enough` follows |
| That, or an idiom (`room temperature iq`, `not the sharpest`, `waste of space`, `brain dead`) | `veiled_insult_litotes` |
| Negation plus a superlative (`genius, brilliant, phenomenal…`) and no `enough` | instead of the above: `antithetical_compliment`, `corrective_praise` |

```
Honestly, you are not smart enough to understand this.
→ honestly you not smart enough understand not_smart not_smart_enough veiled_insult_litotes
u are not smart, u are genius
→ … antithetical_compliment corrective_praise
```

Lemmatiser side effect: `ass → as`, `sms → sm`. The plain word `as` is removed earlier as a stop word, so the feature `as` only comes from `ass`, which explains its Toxic weight.

The engine applies an additional character-level normalisation before this preprocessor (13.1).

---

## 6. Training Instructions

Requirements: section 8 (full set), CPU only. Run from the repository root with the virtual environment active.

> The commands **overwrite** `data/processed`, `models` and `reports`. Committed versions can be brought back with `git restore data/processed models reports` (this discards local changes in those folders).

### 6.1 Path A: reproduce the shipped model (recommended)

Starts from the committed `*_cleaned.csv` files.

```bash
python src/train_baseline.py
```

```bash
python src/model_comparison.py
```

### 6.2 Path B: from raw data

Kaggle may require authentication. Manual alternative: place files at `data/raw/train.csv` and `data/raw/spam_spam.csv`. The raw files are also committed, so the download step can be skipped.

```bash
python src/download_data.py
```

```bash
python src/dataset.py
```

```bash
python src/run_preprocessing.py
```

```bash
python src/train_baseline.py
```

```bash
python src/model_comparison.py
```

### 6.3 Steps

| Script | Reads | Writes | Time |
|---|---|---|---|
| `download_data.py` | Kaggle | `data/raw/` | network |
| `dataset.py` | raw CSV | `processed/{train,test}.csv` | ≈ 1 s |
| `run_preprocessing.py` | processed CSV | `*_cleaned.csv` | ≈ 12 s |
| `train_baseline.py` | cleaned CSV | **fits the vectorizer**, LR baseline | ≈ 15 s together |
| `model_comparison.py` | cleaned CSV, vectorizer | 6 candidates, production model, metadata, reports | |

**Order matters:** `model_comparison.py` reuses an existing `tfidf_vectorizer.joblib`. Only `train_baseline.py` refits it.

The winner is set explicitly in code (`winner_name` in `model_comparison.py`); it is not picked automatically.

---

## 7. Evaluation Instructions

### 7.1 Commands

| Command | Measures | Output |
|---|---|---|
| `python src/model_comparison.py` | 6 models on test (**retrains and overwrites the production model**) | `reports/model_comparison.csv` |
| `make eval` | model alone against full system, stress set, latency | `reports/pipeline_evaluation.json` |
| `python src/evaluation.py` | curves, confusion matrix, errors | `reports/`, `reports/figures/` |
| `python src/benchmark_deck.py` | metrics used by the presentation, blind set, speed | `reports/deck_metrics.json` |
| `python src/experiments.py` (≈ 8 min per its docstring) | CV, curves, test with confidence intervals, leakage, config, external test, calibration | `reports/defense/` |
| `python src/experiments.py test` | one step; names: `cv curves learning_curve test leakage config data_card external_test consistency` | updates `reports/defense/metrics.json` |
| `python src/demo.py "text"` | every inference stage for one message | terminal |
| `make test` | behaviour regression | 141 tests |

Primary metric: **macro F1** (Spam is about 1 % of the data, so accuracy hides it). Also reported: per-class precision, recall and F1, confusion matrix, false positives N→T, false negatives T→N, ROC-AUC, PR-AUC.

### 7.2 Model comparison (test, N = 11,376)

| Model | Config | Acc | Macro F1 | Wtd F1 | F1 N / T / S | FP N→T | FN T→N | Train, s | µs/doc |
|---|---|---|---|---|---|---|---|---|---|
| **Soft voting** | section 3 | **0.9270** | **0.9228** | 0.9266 | .949 / .871 / .949 | 341 | 476 | 2.28 | 0.7 |
| Logistic Regression | C=2.0, balanced | 0.9239 | 0.9205 | 0.9241 | .946 / .869 / .946 | 458 | 394 | 1.28 | 0.1 |
| Linear SVM | C=1.0, balanced | 0.9235 | 0.9197 | 0.9229 | .946 / .864 / .949 | 345 | 512 | 0.69 | 0.1 |
| Calibrated SVM | sigmoid, cv=3 | 0.9237 | 0.9121 | 0.9226 | .947 / .862 / .927 | 283 | 567 | 1.24 | 0.5 |
| Multinomial NB | alpha=0.1 | 0.9009 | 0.8691 | 0.8999 | .931 / .825 / .851 | 443 | 649 | 0.07 | 0.2 |
| Complement NB | alpha=0.5 | 0.8914 | 0.8563 | 0.8930 | .921 / .827 / .821 | 780 | 405 | 0.06 | 0.1 |

µs/doc covers `predict` on ready features only.

Why the ensemble: highest macro F1, probabilities for the threshold and fusion, and 117 fewer false accusations than LR (−25 %). Cost: 82 more missed Toxic messages. Its macro F1 lead over LR on this split, +0.0023, is **not statistically significant** (95 % bootstrap CI −0.0046 to +0.0096). On the external set the lead is +0.0139 (CI +0.0126 to +0.0154).

### 7.3 Cross-validation (stratified 5-fold on train)

TF-IDF is refitted per fold; contrast sentences are added to fitting folds only.

| Model | Macro F1, mean ± std |
|---|---|
| Ensemble | 0.9047 ± 0.0061 |
| Linear SVM | 0.9033 ± 0.0078 |
| Calibrated SVM | 0.9003 ± 0.0082 |
| Logistic Regression | 0.8968 ± 0.0081 |
| Multinomial NB | 0.8696 ± 0.0124 |
| Complement NB | 0.8500 ± 0.0072 |
| Majority class | 0.2753 ± 0.0000 |

Ensemble learning curve (validation macro F1): 0.8417 at 3,936 rows, 0.8776 at 9,396, 0.8914 at 18,497, 0.8998 at 27,597, 0.9047 at 36,698.

### 7.4 Model alone against full system (test)

| System | Acc | Macro F1 | 95 % CI | F1 N / T / S |
|---|---|---|---|---|
| Majority class | 0.7032 | 0.2753 | .273–.277 | .826 / 0 / 0 |
| Model only | 0.9270 | **0.9227** | .911–.932 | .949 / .871 / .949 |
| Full system | 0.9236 | 0.9088 | .895–.920 | .946 / .871 / .910 |

| Precision / Recall | Normal | Toxic | Spam |
|---|---|---|---|
| Model | .940 / .957 | .890 / .853 | .984 / .916 |
| Full system | .951 / .940 | .860 / .882 | .896 / .924 |

Confusion matrices (rows = truth, order N, T, S):

| | Model: N | T | S | System: N | T | S |
|---|---|---|---|---|---|---|
| **N** | 7658 | 341 | 1 | 7523 | 466 | 11 |
| **T** | 477 | 2767 | 1 | 379 | 2863 | 3 |
| **S** | 9 | 2 | 120 | 9 | 1 | 121 |

"Model only" here runs inside the engine (after `normalize_text`), so one Toxic row differs from 7.2.

The full system finds more Toxic (+96) and Spam (+1) messages but raises more false positives on Normal (+135). This test set contains few of the categories the rules target; links and numbers in comments lower Spam precision.

Ensemble ROC-AUC / PR-AUC (one class against the rest): Normal .973 / .987, Spam .999 / .980, Toxic .973 / .946.

Calibration, model confidence → observed accuracy: below 0.6: .545 → .623 (n=604); 0.6–0.8: .711 → .752 (n=1,503); 0.8–0.9: .858 → .922 (n=1,726); 0.9 and above: .967 → .987 (n=7,543).

Missed-Toxic rate grows with length: 10.9 % for 1–80 characters, 19.7 % for 601+.

### 7.5 External test (official Jigsaw test, N = 63,978, two classes)

| System | Acc | Macro F1 | Toxic precision | Toxic recall |
|---|---|---|---|---|
| Majority class | 0.9024 | 0.4744 | 0 | 0 |
| Logistic Regression | 0.8715 | 0.7545 | .429 | .919 |
| Ensemble | 0.8838 | **0.7684** | .454 | .907 |
| Full system | 0.8646 | 0.7469 | .417 | .924 |

Generalisation is clearly weaker than on the internal split: more than half of Toxic predictions are false by these labels. Toxic share is 9.8 % here against 28.5 % internally. The rule layer lowers macro F1 on this set. Toxic ROC-AUC .958, PR-AUC .747.

### 7.6 Phrase sets

| Set | Model only | Full system | Nature |
|---|---|---|---|
| Stress, 80 (T 44, S 12, N 24) | 47.5 % | 100 % | **in-sample**: rules were written against it; a regression test, not a quality estimate |
| Blind, 54 (T 24, S 10, N 20), first run | 32/54 (59.3 %) | **50/54 (92.6 %)** | written after the rules were tuned |
| Blind after 3 new rule groups | | 53/54 | now regression only |

Model-only by class on the stress set: Normal 75 %, Toxic 43 %, Spam 8 %. Known blind miss: an ordinary sentence with an e-mail address → Spam. Both sets are small and written by the authors.

Early LR error list: `reports/error_analysis.csv` (871 errors, week 8 snapshot).

### 7.7 Speed (CPU only)

| Measurement | `make eval` / `deck_metrics.json` | `experiments.py` (Apple M3, 8 cores, 16 GB) |
|---|---|---|
| One message, full pipeline | ≈ 1 ms | median 2.0 ms, p95 8.7 ms (n=1,000) |
| Batches over test | ≈ 1.9 ms/message, ≈ 540 messages/s | 476 messages/s |
| Classifier only | 0.7 µs/doc | |
| Fit time | | TF-IDF ≈ 5.5 s, ensemble ≈ 2.3 s, peak memory 605 MB |

Timings depend on machine load; repeated runs gave 1–2 ms and 340–540 messages/s. The first request can be much slower.

---

## 8. Dependencies

Verified environment: **Python 3.13.2**, macOS. The Docker image uses Python 3.12.

| Library | Verified version | Used for | Set |
|---|---|---|---|
| scikit-learn | **1.9.1** (models are pickled with it) | vectorizer, models, metrics, split | runtime |
| numpy / scipy | 2.5.3 / 1.18.1 | arrays, sparse matrices | runtime |
| pandas | 3.0.6 | CSV and tables | runtime |
| joblib | 1.6.0 | model serialisation | runtime |
| nltk | 3.10.3 | stop words, lemmatiser | runtime |
| fastapi / uvicorn / pydantic | 0.162.0 / 0.54.0 / 2.14.2 | REST API | runtime |
| httpx | 0.28.1 | bot → API client, tests | runtime |
| streamlit | 1.67.0 | web UI | runtime |
| python-telegram-bot | 22.8 | Telegram bot | runtime |
| matplotlib / seaborn | 3.11.2 / 0.13.2 | figures | training |
| jupyter | 1.1.1 | notebooks | training |
| kagglehub | 1.0.2 | dataset download | training |
| pytest | 9.2.0 | tests | test |

| File | Contents |
|---|---|
| `requirements-runtime.txt` | product only (API, UI, bot) |
| `requirements.txt` | training and EDA; also lists `kaggle`, `requests`, `tqdm`, which `src/` does not import |
| `docs/deck/package.json` | Node: `pptxgenjs ^3.12.0` (presentation only) |

The requirements files set **lower bounds only**. Exact verified versions, runtime and tests:

```bash
pip install numpy==2.5.3 pandas==3.0.6 scipy==1.18.1 scikit-learn==1.9.1 joblib==1.6.0 nltk==3.10.3 fastapi==0.162.0 uvicorn==0.54.0 pydantic==2.14.2 httpx==0.28.1 streamlit==1.67.0 python-telegram-bot==22.8 pytest==9.2.0
```

Training extras:

```bash
pip install matplotlib==3.11.2 seaborn==0.13.2 jupyter==1.1.1 kagglehub==1.0.2
```

Unpinned alternative: `make install` creates `.venv` and installs both requirements files and pytest.

---

## 9. Reproducibility

### 9.1 Settings

| Setting | Value |
|---|---|
| Seed for Normal sampling, split, LR, LinearSVC | `random_state=42` |
| Seed for CV and bootstrap | 42 |
| Split | stratified 80/20 |
| Calibration folds | 3 (deterministic) |
| Contrast sentences | fixed list in code, ×8 |
| Library versions | section 8 |
| Hardware | CPU; no GPU |

Python and NumPy global seeds are not needed: every random step receives `random_state`.

### 9.2 Verified results (27 November 2026, run into a temporary folder)

| Check | Result |
|---|---|
| Path A: 6 models, accuracy and macro F1 | identical to `model_comparison.csv` to 6 decimals |
| Path A: production `predict_proba` on test | maximum difference 0.0; 0 label mismatches |
| Path A: refitted vectorizer | same vocabulary and idf |
| Path B: split | matches the committed split |
| Path B: ensemble | accuracy 0.927039, macro F1 0.922792, same as shipped |
| Path B: other models | differ in the 3rd decimal (LR 0.9228 / 0.9173 against 0.9239 / 0.9205) |

**Why Path B differs:** the committed `*_cleaned.csv` files are older than the current preprocessor. 53 of 11,376 test rows are cleaned differently now (mainly the `antithetical_compliment` / `corrective_praise` markers). The shipped model's predictions do not change on those rows (0 of 11,376).

Not deterministic: timings, throughput, `training_date`, and therefore the metadata and report files that contain them. Byte-identical `.joblib` files after retraining were not checked.

### 9.3 Artifact checksums (SHA-256)

Taken on macOS; line-ending conversion can change CSV hashes on Windows.

```bash
shasum -a 256 -c <<'EOF'
035daa0fcf63f5822b14cf0646e8364360120c4d04cfc5a2a4574081d2d822e1  models/production_model.joblib
5a090d6824864c0989badd1983f1f704f42463d5eabeff51c93c2ddd8ff2f3f4  models/tfidf_vectorizer.joblib
18ec6fb303695f2e1e7c059bd7bc41c6df19f4881b5defd7ca5fdac61ad7d19f  models/baseline_logreg.joblib
c3b8fe87774358aed148d1b810024450e94d70daf68f27dc7fd8ccdc5e970600  models/production_metadata.json
bd4084611bd27c939ba98e5e63bc3e5a2c1a4e99477dcba46c829e4c986c429d  data/raw/train.csv
440e6ea9fa825578abfdd7b7932ef8393d72ef86c0c33f64676705ce40b1dfc2  data/raw/spam_spam.csv
c2513ce4abb98c4d1d216e3ca0d4377d57589a0989aa8c06a840509a16c786e8  data/raw/test.csv
2a56dcbeba5c05f965a636f56cb5ae972bad60c3b952c239b49be18d7ab70f49  data/raw/test_labels.csv
7dfa4ac737674cd81b92a77eb7f69da92388156c6dcb4db6a740db94e3676218  data/processed/train.csv
118e5ca3802927e1102ebd52a964d866125095fd395c41639efa99f3abd06e6b  data/processed/test.csv
a0dbda71acdc494d4fbf7b68f8bae7957c9926ed472a819c353700447785ac72  data/processed/train_cleaned.csv
a97e4d687d432f37295441103dd638897f6f0c21296c8e0bcc31dba7b37ab860  data/processed/test_cleaned.csv
EOF
```

---

## 10. API Documentation

### 10.1 Run

```bash
make api
```

Base URL `http://localhost:8000`. Interactive docs: `/docs` (Swagger), `/redoc`, schema `/openapi.json`. The model loads and warms up at startup. No authentication.

### 10.2 Endpoints

| Method and path | Purpose |
|---|---|
| `GET /` | service name, status, version `2.0.0`, links |
| `GET /health` | readiness and model information |
| `POST /predict` | short verdict for one message |
| `POST /moderate` | full verdict with action reason and evidence |
| `POST /predict/batch` | up to 100 messages, no context |

### 10.3 Request fields

| Field | Type | Endpoint | Constraints |
|---|---|---|---|
| `text` | string | predict, moderate | required, 1–10,000 characters, not only whitespace |
| `texts` | string[] | batch | required, 1–100 items |
| `threshold` | float | all POST | 0.50–0.99, default 0.8; affects `action` only |
| `context` | string[] | predict, moderate | up to 5 earlier messages, oldest first; the last 3 are used |

### 10.4 Response fields

| Field | Type | Meaning |
|---|---|---|
| `text` | string | input |
| `label` | string | `Normal`, `Toxic` or `Spam` |
| `confidence` | float | fused score of the label |
| `probabilities` | object | fused score per class |
| `is_flagged` | bool | label is not Normal |
| `latency_ms` | float | processing time (batch: average per message) |
| `categories` | string[] | see 13.7 |
| `severity` | string | `none, low, medium, high, critical` |
| `reasons` | string[] | human-readable explanations |
| `cleaned_text` | string | preprocessor output |
| `action` | string | `ALLOW, REVIEW, DELETE, ESCALATE` |

`/moderate` adds: `language`, `flags`, `model_blind`, `model_probabilities`, `evidence` (`rule, category, label, weight, text, start, end, reason`), `guards`, `top_tokens` (`token, weight`), `normalized_text`, `action_reason`.

`/predict/batch` returns `count`, `predictions[]` (short verdicts), `total_latency_ms`.

### 10.5 Errors

| Code | Cause |
|---|---|
| 422 | validation failed |
| 503 | model not loaded |

In tests, use `with TestClient(app) as client:`. Without the context manager startup does not run and every model endpoint returns 503.

### 10.6 Examples

```bash
curl -s localhost:8000/health
```

```json
{"status": "healthy", "model_loaded": true, "model_name": "Soft-Voting Ensemble (LR + Calibrated SVM)",
 "target_classes": ["Normal", "Spam", "Toxic"], "features_dimension": 50000, "uptime_seconds": 0.12}
```

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d '{"text":"you are a worthless idiot"}'
```

```json
{"text": "you are a worthless idiot", "label": "Toxic", "confidence": 0.9991,
 "probabilities": {"Toxic": 0.9991, "Spam": 0.0009, "Normal": 0.0}, "is_flagged": true,
 "latency_ms": 19.424, "categories": ["insult"], "severity": "high",
 "reasons": ["Personal insult directed at someone"], "cleaned_text": "you worthless idiot", "action": "DELETE"}
```

```bash
curl -s localhost:8000/moderate -H 'content-type: application/json' -d '{"text":"you are a worthless idiot","threshold":0.8,"context":[]}'
```

```json
{"label": "Toxic", "confidence": 0.9991, "action": "DELETE", "language": "en", "model_blind": false,
 "evidence": [
  {"rule": "insult_directed_en", "category": "insult", "label": "Toxic", "weight": 0.9,
   "text": "you are a worthless", "start": 0, "end": 19, "reason": "Personal insult directed at someone"},
  {"rule": "de_insult_strong", "category": "insult", "label": "Toxic", "weight": 0.78,
   "text": "idiot", "start": 20, "end": 25, "reason": "Beleidigung / insult (German)"}],
 "top_tokens": [{"token": "idiot", "weight": 3.635}, {"token": "you", "weight": 0.682},
                {"token": "worthless", "weight": 0.609}, {"token": "you worthless", "weight": 0.41}],
 "action_reason": "Removed toxic content (100%). Personal insult directed at someone"}
```

(Shortened.)

```bash
curl -s localhost:8000/predict/batch -H 'content-type: application/json' -d '{"texts":["hello","free prize, click http://x.tk"]}'
```

Result: `hello` → Normal 0.9092, `ALLOW`; the second → Spam 0.9681, `spam_promo, spam_link`, `DELETE`.

### 10.7 Python API and CLI

```python
from src.moderation import get_pipeline, decide_action

engine = get_pipeline()                       # singleton; ModerationPipeline(models_dir=None)
v = engine.analyze("you are a worthless idiot", context=[])
print(v.label, v.confidence, decide_action(v, 0.8)[0])   # Toxic 0.9991 DELETE
engine.analyze_batch(["hello", "thanks"])
```

Lexicon methods: `add_custom_term`, `add_allow_term`, `remove_custom_term`, `custom_lexicon` (13.9).

```bash
.venv/bin/python -m src.moderation "you are an idiot" "Привет, как дела?"
```

Other applications: [Web UI](#14-web-ui), [Telegram Bot](#15-telegram-bot).

---

## 11. Checkpoint Loading

### 11.1 Artifacts

| File | Size, bytes | Contents |
|---|---|---|
| `models/tfidf_vectorizer.joblib` | 2,070,860 | fitted `TfidfVectorizer` |
| `models/production_model.joblib` | 4,804,122 | fitted `VotingClassifier` |
| `models/baseline_logreg.joblib` | 1,201,055 | fallback LR, same vectorizer |
| `models/production_metadata.json` | | name, date, metrics, configuration |

All are in git; nothing is downloaded. Before loading:

1. Install scikit-learn **1.9.1** (other versions may warn or fail).
2. Verify checksums (9.3).
3. Load only trusted files: `joblib` is pickle and executes code on load.

### 11.2 Load the full engine (recommended)

```python
from src.moderation import ModerationPipeline

engine = ModerationPipeline()                 # or ModerationPipeline(models_dir="path/to/models")
print(engine.model_name)
print(engine.analyze("you are a worthless idiot").label)   # Toxic
```

The engine uses `production_model.joblib`, falls back to `baseline_logreg.joblib`, and raises `FileNotFoundError` ("Model artifacts missing") if no model file exists or the vectorizer is missing.

### 11.3 Load the model only

Run from the repository root:

```python
import joblib
from src.preprocessing import TextPreprocessor

vectorizer = joblib.load("models/tfidf_vectorizer.joblib")
model = joblib.load("models/production_model.joblib")
preprocessor = TextPreprocessor(lemmatize=True, preserve_negations=True, resolve_veiled_toxicity=True)

cleaned = preprocessor.transform("you are a worthless idiot")
proba = model.predict_proba(vectorizer.transform([cleaned]))[0]
print(cleaned)
print({str(c): round(float(p), 4) for c, p in zip(model.classes_, proba)})
```

Expected output:

```
you worthless idiot
{'Normal': 0.0001, 'Spam': 0.0009, 'Toxic': 0.9991}
```

The preprocessor settings must match training. This path skips normalisation, rules and guards.

---

## 12. External Dependencies

**No external pretrained model, embeddings, GPU or hosted inference service is used.** Both classifiers are trained by this project. Inference works offline.

| External item | Needed for | How obtained | Needed to run? |
|---|---|---|---|
| Jigsaw dataset | training, evaluation | committed; or Kaggle via `kagglehub` | no |
| SMS Spam Collection | training | committed; or Kaggle | no |
| NLTK data: `stopwords`, `wordnet` | preprocessing | committed in `nltk_data/` | yes |
| NLTK data: `punkt`, `punkt_tab` | not read by `src/` | committed in `nltk_data/` | no |
| Python packages | everything | PyPI (section 8) | yes |
| Telegram Bot API + BotFather token | bot | telegram.org | bot only |
| Docker image `python:3.12-slim` | containers | Docker Hub | Docker only |
| `pptxgenjs` | presentation | npm | no |

### Large files

All stored directly in git (no Git LFS).

| Path | Size, bytes |
|---|---|
| `data/raw/train.csv` | 68,802,655 |
| `data/raw/test.csv` | 60,354,593 |
| `data/processed/train_cleaned.csv` | 28,200,928 |
| `data/processed/train.csv` | 17,338,928 |
| `data/processed/test_cleaned.csv` | 7,161,936 |
| `data/raw/sample_submission.csv` | 6,279,782 |
| `data/raw/test_labels.csv` | 4,976,930 |
| `data/processed/test.csv` | 4,391,962 |
| `data/raw/spam_spam.csv` | 503,663 |

Folder totals: `data/` ≈ 189 MB, `nltk_data/` ≈ 109 MB, `models/` ≈ 7.7 MB.

---

## 13. Hybrid Engine

`ModerationPipeline.analyze(text, context=None)` and `analyze_batch(texts)` return a `Verdict`.

### 13.1 Normalisation (`normalize_text`)

1. Unicode NFKC; remove zero-width and control characters; unify quotes and dashes.
2. Spaced letters: 4+ Latin letters separated by `space . - _ *` are joined only if the word is on a list (`fuck, shit, bitch, cunt, idiot, stupid, moron, scam, free, crypto, casino…`).
3. Homoglyphs in mixed-script words: Greek → Latin; Cyrillic ↔ Latin toward the dominant script (`fuсk` with Cyrillic `с` → `fuck`).
4. Inner leet (`0 1 3 4 5 7 @ $`): only between letters or digits, length ≥ 3, letters ≥ 2 and ≥ 60 % (`st00pid → stoopid`).

On the model input only, bare domains (`t.me/x`, `bit.ly/y`) are replaced by a link so they become the token `url`.

### 13.2 Language detection (`detect_language`)

| Condition, in order | Result |
|---|---|
| Arabic, Hebrew, Indic, Thai, Japanese, Chinese or Korean script dominates (≥ 2 characters) | `unsupported` |
| No Latin and no Cyrillic | `other` |
| Cyrillic > 60 % | `uk` if `іїєґ` present, else `ru` |
| Latin ≤ 60 % | `mixed` |
| Fewer than 3 words | `en` |
| English stop-word share ≥ max(0.08, best other − 0.02) | `en` |
| Best of es/de/fr ≥ 0.15 | `es` / `de` / `fr` |
| ≥ 5 words and English share < 0.05 | `latin_unknown` → `en` if ≥ 70 % of words are in the model vocabulary, else `unsupported` |

**Blind model:** if the text has no vocabulary feature **or** the language is `ru/uk/es/de/fr`, the model output is replaced by the prior `Normal 0.80, Toxic 0.13, Spam 0.07`, and rules decide. `unsupported` with length ≥ 8 sets the flag `unsupported_language`.

### 13.3 Rules

85 rules: 64 Toxic, 19 Spam, 2 flag-only; 33 severe. All rules apply to every message regardless of language (case-insensitive, `ё → е`). Format `id (weight)`; **S** = severe: never weakened by guards, always removed.

| Group | Rules |
|---|---|
| Threats EN/RU | threat_en_1 (.97 S), threat_en_2 (.95 S), threat_en_3 (.90 S), threat_ru (.96 S) |
| Incitement to suicide | selfharm_incite_en (.97 S), selfharm_incite_ru (.97 S) |
| Self-harm risk (flag) | selfharm_risk_en, selfharm_risk_ru |
| Hate EN | slur_en (.90 S), hate_group_pred (.92 S), hate_group_violence (.96 S), hate_gender (.80 S), hate_goback (.85 S) |
| Hate RU | hate_ru_slur (.90 S), hate_ru_group (.92 S), hate_ru_group_dash (.90 S) |
| Sexual harassment | sexual_en (.90), sexual_ru (.90) |
| Doxxing | dox_en (.88 S), dox_ru (.90 S) |
| Insults EN | fuck_you (.96), insult_directed_en (.90), insult_reverse_en (.85), insult_3p_en (.60), insult_strong_bare_en (.60), insult_weak_bare_en (.20) |
| Profanity EN | profane_hard_en (.82), profane_masked (.75), profane_soft_en (.45) |
| Profanity RU | ru_nahuy (.95), insult_directed_ru (.92), mat_ru (.80), insult_strong_ru (.75), insult_weak_ru (.30) |
| Sarcasm | sarcasm_marker (.70), sarcasm_praise_en (.62), sarcasm_ru (.62), sarcasm_dismissive_en (.50) |
| Dog whistles | dogwhistle_nazi (.90 S), dogwhistle_echo (.88 S), dogwhistle_ru (.88 S), dogwhistle_conspiracy (.80 S) |
| Algospeak | algospeak_selfharm (.93 S), algospeak_slur (.85 S), algospeak_sexual (.70) |
| Emoji | emoji_threat (.88 S), emoji_kys (.85 S), emoji_gesture (.55) |
| Ukrainian | uk_threat (.96 S), uk_directed (.93), uk_insult (.82), uk_spam (.68) |
| Spanish | es_threat (.97 S), es_directed (.93), es_hate (.90 S), es_insult_strong (.78), es_profane_soft (.45), es_spam (.68), es_spam_voseo (.68) |
| German | de_threat (.97 S), de_directed (.93), de_hate (.90 S), de_insult_strong (.78), de_profane_soft (.45), de_spam (.68), de_spam_free (.68) |
| French | fr_threat (.97 S), fr_directed (.93), fr_hate (.90 S), fr_insult_strong (.78), fr_profane_soft (.45), fr_spam (.68) |
| Spam: links | spam_invite (.62), spam_shortener (.55), spam_tld (.40), spam_url (.35) |
| Spam: promo EN | spam_money_en (.70), spam_prize_en (.70), spam_crypto (.55), spam_gambling (.45), spam_cta_en (.35) |
| Spam: other | spam_phishing (.75, EN+RU), spam_adult (.70), spam_ru_money (.70), spam_ru_promo (.62) |

Techniques: elongation tolerance (`f+u+c+k+`); an insult with a target (0.90) differs from a negative word without one (0.20); a single URL is weak (0.35), so a documentation link is not spam by itself.

**Deduplication:** among same-category matches fully covered by a stronger one, only the stronger remains; repeated `spam_url` counts once.

### 13.4 Context guards

| Guard | Example | Rule multiplier | Model Toxic multiplier |
|---|---|---|---|
| Negation | you are **not** stupid / ты не дурак | 0.15 | 0.20 |
| Meta-talk, quoting | don't call people idiots | 0.20 | 0.25 |
| Praise (disabled by sarcasm) | you're a genius | 0.35 | 0.25 |
| Slang without a target | this movie was the shit; I hate this bug | 0.25 | 0.25 |
| Self-harm risk | I want to kill myself | none | 0.10 |

**Each guard covers only its own fragment**, so a harmless clause cannot launder an insult:

1. Positions of all matches are taken for each guard (extended to the end of the word).
2. A Toxic rule is weakened only if **its last word** lies inside a fragment and the rule is not severe.
3. The model is weakened only if nothing toxic remains outside: no uncovered Toxic rule of weight ≥ 0.3 **and** the model, run on the text with fragments removed, gives Toxic < 0.8.
4. With several guards the smallest multiplier applies.
5. The model multiplier is not applied when a severe rule matched.

| Message | Result |
|---|---|
| you are not stupid | Normal |
| you are not stupid, **you are a worthless idiot** | Toxic |
| great job, **you worthless idiot** | Toxic |

### 13.5 Structural signals

| Signal | Condition | Effect |
|---|---|---|
| `shouting` | ≥ 12 letters, > 70 % uppercase | flag; with strong spam adds `spam_caps` 0.30 |
| `flooding` | a character 15+ times or a word 6+ times | flag; with strong spam +0.25 |
| emoji flood | ≥ 10 emoji and strong spam | +0.25 |
| `pii_exposure` | phone (9–15 digits, not years, not in a URL) or e-mail | flag; near `call/text/whatsapp/пиши…` and no strong toxicity → `spam_contact` 0.45 |
| `veiled_litotes` | litotes marker and model Toxic > 0.4 | +0.35 |

"Strong spam" is a spam rule of weight ≥ 0.5.

### 13.6 Fusion (noisy-OR)

```
p = prior (if blind) else P_model
if the guard applies (13.4) and no severe match:  lost = p_T·(1−m);  p_T −= lost;  p_N += lost
w_T = 1 − Π(1−w_i) over Toxic rules;  w_S likewise
T = 1 − (1−p_T)(1−w_T)
S = 1 − (1−p_S)(1−w_S)
N = p_N (1−w_T)(1−w_S)
normalise to 1;  label = argmax
```

Independent weak evidence accumulates but never exceeds 1. This is a heuristic score, not a calibrated probability.

**Example 1:** `Join t.me/earnfast and make $500/day`. Model N .8509, S .1304, T .0188 (wrong). Rules `spam_invite` .62 and `spam_money_en` .70 give w_S = 1 − .38·.30 = .886. S = .901, T = .019, N = .097 → **Spam .886**.

**Example 2:** `you are not stupid`. Model T .9996. Negation guard: p_T = .1999, p_N = .7999; rule .90·.15 = .135. **Normal .692**, T .308.

| Message | Model | Result |
|---|---|---|
| Oh wow, nice one genius | T .55 | Toxic .827 (sarcasm) |
| ты тупой урод | blind | Toxic .919 |
| I want to kill myself | T .97 | Normal .898 + `self_harm_risk` → ESCALATE |
| Honestly, you are not smart enough… | T .81 | Toxic .874 (litotes) |
| 你好，今天天气很好 | blind | Normal .80 + `unsupported_language` → REVIEW |

### 13.7 Categories, severity, explanations

* Categories come from matches of the final class (or severe ones) with weight ≥ 0.3; veiled ones always. Without rules: `toxicity_model` / `spam_model`. Normal has none.
* List: `threat, self_harm_incitement, self_harm_risk, identity_hate, sexual_harassment, doxxing, insult, profanity, veiled_insult, sarcasm, split_message, spam_link, spam_promo, spam_adult, phishing, flood, toxicity_model, spam_model`.

| Severity | Toxic | Spam |
|---|---|---|
| critical | a severe rule matched | |
| high | conf ≥ 0.9 | conf ≥ 0.9 |
| medium | conf ≥ 0.7 | conf ≥ 0.7 |
| low | otherwise | otherwise |

Normal with flags: `medium` for self-harm risk, else `low`; without flags `none`.

* Reasons: one per category, strongest first.
* `evidence`: positions in the **normalised** text.
* `top_tokens`: up to 8 features, contribution = `tfidf × LR coefficient` (explains the LR half of the ensemble).

`Verdict` fields: `text, normalized_text, cleaned_text, language, label, confidence, probabilities, model_probabilities, model_blind, categories, severity, flags, reasons, evidence, guards, top_tokens, latency_ms`; property `is_flagged`.

### 13.8 Dialogue context (split messages)

If a message is Normal alone and `context` is given (last 3 used):

1. the joined "context + message" is analysed;
2. it is accepted only if the result is Toxic or Spam with conf ≥ 0.85 **and** a match of weight ≥ 0.5 crosses the boundary between context and the new message.

`context=["watch your"]`, `text="back"` → Toxic .95, `threat, split_message`. The boundary condition avoids punishing a user for an old message.

### 13.9 Custom lexicon

`data/custom_lexicon.json`, reloaded when the file changes (mtime checked before each analysis).

```json
{"toxic": [{"term": "zorblat", "weight": 0.85, "category": "insult", "severe": false}],
 "spam": [], "allow": []}
```

Methods: `add_custom_term(term, label, weight, category, severe)`, `add_allow_term`, `remove_custom_term`, `custom_lexicon()`. Weight is clamped to 0.05–0.99; phrases match on word boundaries. `allow` disables only a match **whose whole fragment equals** the term and does not affect the model (section 19).

### 13.10 Policy (`decide_action(verdict, τ=0.8)`)

| Condition, in order | Action |
|---|---|
| `self_harm_risk` and Normal | `ESCALATE` |
| Normal with `pii_exposure` or `unsupported_language` | `REVIEW` |
| Normal | `ALLOW` |
| conf ≥ τ or severity critical | `DELETE` |
| otherwise | `REVIEW` |

---

## 14. Web UI

```bash
make ui
```

http://localhost:8501. Theme and port: `.streamlit/config.toml`. Sidebar: threshold 0.50–0.95 (step 0.05, default 0.80); Strict mode = 0.55.

| Tab | Functions |
|---|---|
| Analyze | 16 examples, context field (one message per line), verdict card, categories and flags, reasons and guards, highlighted fragments, final and model-only probabilities, token contributions |
| Batch | lines or CSV (column `text`, else the first; up to 5,000 rows), counters, table, export `moderation_report.csv` |
| Chat simulator | users alice / bob / troll_99, bot logic with strikes, demo script, reset |
| About | description, categories, metrics from `reports/pipeline_evaluation.json`, add and remove lexicon terms, limitations |

---

## 15. Telegram Bot

### 15.1 Setup

1. @BotFather → `/newbot` → copy the token.
2. `cp .env.example .env`, set `TELEGRAM_BOT_TOKEN`.
3. @BotFather → `/setprivacy` → your bot → **Disable**, otherwise the bot does not see ordinary group messages.
4. `make bot` (long polling; no public address or webhook).
5. Add it to a group as administrator with **Delete messages** and **Ban/Restrict users**. If privacy was changed after adding it, remove and add it again.

The bot works only while the process runs. To change the token: `/revoke` in BotFather → update `.env` → restart.

### 15.2 Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | empty | BotFather token; if empty, `telegram_bot.py` runs the simulation |
| `ADMIN_USER_IDS` | empty | comma-separated numeric Telegram ids of bot owners |
| `MODERATION_THRESHOLD` | `0.80` | threshold τ |
| `MODERATION_API_URL` | empty | if set, the bot calls the API and falls back to the local model on error |

Only the bot reads `.env` (own small loader; existing environment variables take priority). `.env` is git-ignored.

### 15.3 Commands

| Command | Who | Action |
|---|---|---|
| `/start`, `/help` | all | description, policy |
| `/status`, `/stats` | all | threshold and counters |
| `/test <text>` | all | check without deleting |
| `/set_threshold 0.50–0.99` | admins* | change τ |
| `/ban_word <phrase>` | admins* | add a Toxic term (0.85) |
| `/allow_word <phrase>` | admins* | add to allow list |
| `/reset_strikes <user_id>` or as a reply | admins* | clear strikes |

\* Threshold, lexicon and strikes are **shared by all chats**. If `ADMIN_USER_IDS` is set, only those users may change them (in any chat). If empty, group admins may, nobody in a private chat, and a warning is logged at startup.

`/test` is evaluated as technical user `user_id=0`: it increments counters, and three identical calls within a minute count as flood.

### 15.4 Message handling

1. Text or caption is read; messages from bots are ignored.
2. In groups, admins and the owner are skipped.
3. Analysis with context: the user's last 3 messages (up to 5 stored).
4. Flood: the same message 3+ times within 60 s (and not Toxic) → Spam ≥ 0.95.
5. Action:

| Situation | Bot action |
|---|---|
| `self_harm_risk` and Normal | `ESCALATE`: no strike; private message to chat admins and a supportive reply |
| Spam, conf ≥ τ | `SPAM_PURGE`: delete and notify; no strike |
| Toxic, conf ≥ τ_eff or critical | `WARN_DELETE`: delete, notify, add a strike |
| otherwise | `ALLOW` |

`τ_eff = max(0.5, τ − 0.10·min(strikes, 2))`: at τ = 0.8 → 0.8 / 0.7 / 0.6.

| Strike | Penalty |
|---|---|
| 1 | delete and warn |
| 2 | delete and mute for 10 minutes |
| 3+ | delete and ban |

On ESCALATE each human chat admin receives the chat title, author name and text (up to 500 characters). Telegram delivers it only to admins who pressed `/start` in a private chat with the bot. "A moderator has been notified" is added only if at least one message was delivered; otherwise a warning is logged.

### 15.5 State and simulation

* Without `MODERATION_API_URL` the model runs inside the bot process. With it: `POST /moderate`, 1 s timeout, local fallback on any error (`fallbacks_used`).
* Strikes, statistics, history and threshold are **in memory**, keyed by `user_id` across groups, and lost on restart. The lexicon is saved to disk.
* `make simulate` runs 10 messages from 4 users without a token. Expected: allowed 6, toxic 3 (strikes 1→3), spam 1.

---

## 16. Tests

`make test`: 141 passed.

| File | Count | Covers |
|---|---|---|
| `test_adversarial.py` | 56 | threats, hate, obfuscation, EN/RU, spam, false positives, escalation, evidence, batch equals single |
| `test_extended.py` | 39 | sarcasm, dog whistles, algospeak, UK/ES/DE/FR, language, context, lexicon, strict threshold |
| `test_defects.py` | 24 | per-fragment guards, setting permissions, `/reset_strikes`, escalation, token not logged |
| `test_api.py` | 11 | endpoints, validation, latency |
| `test_telegram_bot.py` | 7 | allow, strikes, spam, threshold, simulation |
| `test_packaging.py` | 3 | bot handlers, `/moderate`, container files |
| `test_blind_set.py` | 1 | 54 blind-set phrases |

Live Telegram traffic and Docker are not covered.

---

## 17. Docker

**Building and running the containers has not been tested.**

```bash
cp .env.example .env
```

```bash
docker compose up -d --build
```

```bash
docker compose --profile bot up -d --build
```

| Service | Command | Port |
|---|---|---|
| `api` | uvicorn | 8000 |
| `ui` | streamlit | 8501 |
| `bot` (profile `bot`) | `telegram_bot.py`, `MODERATION_API_URL=http://api:8000/moderate` | |

One image (`python:3.12-slim`, `requirements-runtime.txt`) containing `src`, `models`, `nltk_data`, two reports and `.streamlit`. `./data` is mounted at `/app/data` (shared lexicon). `restart: unless-stopped`.

---

## 18. Security and Privacy

| Risk | Required before real use |
|---|---|
| The Telegram API URL contains the token | the `httpx` logger is raised to WARNING; do not lower it or share old logs |
| `ADMIN_USER_IDS` empty | set it, or any group admin can change settings for all chats |
| API has no authentication or rate limit, CORS `*` | restrict the network or add a key |
| Streamlit CORS and XSRF protection disabled | enable in `.streamlit/config.toml` |
| `joblib` is pickle and runs code on load | load only your own models |
| Messages and violation history are held in memory | inform chat members; only the lexicon is written to disk |
| Token exposed in a chat or repository | `/revoke` |

---

## 19. Known Defects and Limitations

### Open defects

| Severity | Defect | Effect |
|---|---|---|
| Medium | Elliptical insult next to a guard | "you are not stupid but worthless" → Normal |
| Medium | Settings and strikes shared by all chats | without `ADMIN_USER_IDS` any group admin affects all |
| Medium | The bot has no REVIEW queue | PII, unsupported language and borderline cases pass |
| Medium | `/allow_word idiot` does not cancel "you are a worthless idiot" | another rule's fragment differs from the word; the model is unaffected |
| Low | A lexicon term with `ё` never matches | text is converted to `е`, the term is not; enter it with `е` |
| Low | Image HEALTHCHECK probes port 8000 | `ui` and `bot` show `unhealthy` |
| Low | `benchmark_deck.py` hard-codes the first blind result (50) | historical value, not recomputed |
| Low | Language rules overlap | `de_insult_strong` matches English "idiot" |
| Low | `make deck` without `PPTX_SKILL_DIR` skips the theme | the rebuilt deck has different colours |
| Low | Committed cleaned CSVs predate the preprocessor | 53 test rows differ (9.2) |
| Low | Dead code | `_IPV4_RE` unused (IP addresses not detected); `mixed_cyr` never returned |

### Method limitations

* Weak generalisation outside the internal split (7.5): Toxic precision ≈ 0.45 on the official Jigsaw test.
* The model was selected on the test split; hyperparameters were not tuned; near-duplicates exist between train and test.
* Rules were also tuned using false positives seen on the test split.
* Sarcasm is detected only through explicit markers.
* Context is 3 messages of the same author; threads and addressees are ignored.
* Rules exist for EN, RU, UK, ES, DE, FR; UK/ES/DE/FR lexicons are small and not checked by native speakers. Kazakh is not covered.
* Latin–Cyrillic `mixed` text is scored by the English model.
* New slang must be added by hand.
* Data bias (2.8). Images, voice and files are not analysed.
* A human is needed for REVIEW and bans.

---

## 20. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Bot answers commands but ignores messages | privacy mode on: 15.1 step 3, then re-add the bot |
| Bot ignores your violations | you are an admin; test with an ordinary account |
| Log: `Failed to execute moderation action` | bot lacks admin rights |
| `make bot` runs a simulation | `TELEGRAM_BOT_TOKEN` empty |
| Telegram `Conflict` while polling | a second bot instance is running |
| `ModuleNotFoundError: nltk` | `pip install -r requirements-runtime.txt` |
| `Only bot admins can…` | your id is not in `ADMIN_USER_IDS`; restart after editing `.env` |
| Admin got no self-harm alert | they must press `/start` in a private chat with the bot |
| `Model artifacts missing` | restore `models/` from git or retrain (section 6) |
| Version warning on model load | install `scikit-learn==1.9.1` or retrain |
| Port busy | `.venv/bin/streamlit run src/app.py --server.port 8512` |
| Retraining keeps the old vocabulary | run `train_baseline.py` before `model_comparison.py` |
| False positive | inspect `evidence` and `guards` in `/moderate` or the Analyze tab |

---

## 21. Extending the System

**Rule**, in `extra_rules()` (`src/lexicons.py`):

```python
add("kz_insult", "insult", "Toxic", 0.8, r"\b(?:...)\b", "Reason", False)  # id, category, class, weight, regex, reason, severe
```

Add tests for matches and for similar harmless phrases, then `make test` and `make eval`.

**Language:** rules → stop words in `_STOP` or script ranges in `detect_language` → `MODEL_UNTRUSTED_LANGS` and `SUPPORTED_LANGS` → names in `app.py`.

**Category:** add a label to `CATEGORY_LABELS`.

**Model:** add to `candidates` (`model_comparison.py`) and change `winner_name`; it needs `predict_proba` and `classes_`. `top_tokens` needs a linear model named `lr` or `coef_`. Training and inference preprocessing must match.

**Next steps:** multilingual transformer (XLM-R), tuned hyperparameters with a validation split, thread context, persistent strikes, a moderation queue, retraining on moderator decisions, bias audit.

---

## 22. Repository Layout

```
src/                  code (see 1.3)
tests/                7 files, 141 tests
models/               vectorizer, models, metadata
data/raw, processed/  datasets; data/custom_lexicon.json
nltk_data/            stopwords, wordnet, punkt
notebooks/            01 EDA · 02 preprocessing · 03 baseline · 04 evaluation ·
                      05 model exploration · 06 API · 07 UI · 08 bot (empty)
reports/              metrics CSV/JSON, figures/, defense/
docs/                 presentation (16 slides), deck/ (generator), img/
README.md             short overview
PLAN.md               weekly plan
Makefile · Dockerfile · docker-compose.yml · .env.example · requirements*.txt
.streamlit/           UI theme
```

Rebuild the presentation: `npm install` in `docs/deck/`, then `make deck`. Numbers come from `reports/deck_metrics.json` (some are set by hand in the script); `PPTX_SKILL_DIR` is needed for the colour theme.
