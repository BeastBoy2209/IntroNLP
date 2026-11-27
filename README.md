# Moderation Studio — Anti-Toxic & Anti-Spam System

Real-time content moderation for chats and communities. It classifies every message as **Normal / Toxic / Spam**, explains *why*, and acts: delete, warn, mute, ban, or escalate to a human.
Ships as a **REST API**, a **web UI**, and a **Telegram group-guardian bot**.

> Course project · Introduction to NLP · Timur Kharitonov, Danial Kairov

| | |
|---|---|
| Languages | English, Russian, Ukrainian, Spanish, German, French (others → flagged for review in the API and UI) |
| Detects | insults, profanity, threats, self-harm incitement, identity hate, dog-whistles, sexual harassment, doxxing, phishing, crypto/promo/adult spam, flooding, sarcasm cues, split-message attacks |
| Speed | ≈ 1–2 ms per message on a laptop CPU |
| Quality | macro-F1 **0.909** on 11 376 held-out messages · **92.6 %** on a fresh blind set vs 59 % for the model alone |
| Tests | **141** passing |
| Presentation | [`docs/Moderation_Studio.pptx`](docs/Moderation_Studio.pptx) — 16 slides, speaker notes (RU), `make deck` rebuilds it from `reports/deck_metrics.json` |

---

## Quickstart

### A. Local (Python 3.12+)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-runtime.txt pytest
make test          # 141 tests
make ui            # http://localhost:8501   — web UI
make api           # http://localhost:8000/docs — REST API
make simulate      # Telegram scenario in the terminal, no token needed
```

Model files are already in `models/`; nothing needs training to run the product.

### B. Docker

```bash
cp .env.example .env              # add TELEGRAM_BOT_TOKEN if you want the bot
docker compose up -d --build                    # API :8000 + UI :8501
docker compose --profile bot up -d --build      # + Telegram bot
```

### C. Telegram bot — go live in 5 minutes

1. In Telegram open **@BotFather** → `/newbot` → copy the token.
2. Put it in `.env`: `TELEGRAM_BOT_TOKEN=123456:ABC...`
3. In BotFather: `/setprivacy` → your bot → **Disable** (so the bot can read group messages).
4. Run `make bot` (or the compose `bot` profile).
5. Add the bot to your group and **make it an admin** with *Delete messages* and *Restrict/Ban users*.

Group admins are never moderated; edits and photo captions are checked, messages from bots are skipped.

**Admins.** Threshold, lexicon and strikes are shared by all chats. Set `ADMIN_USER_IDS` in `.env` to your numeric Telegram id so only you can change them; if it is empty, any group admin can (never a private-chat user).

| Command | Who | What |
|---|---|---|
| `/start`, `/help` | everyone | intro, rules, strike policy |
| `/status`, `/stats` | everyone | engine health, counters |
| `/test <text>` | everyone | classify without penalty (shows categories & reasons) |
| `/set_threshold 0.5–0.99` | admins | removal confidence threshold τ |
| `/ban_word <term>` | admins | teach new slang immediately (no retraining) |
| `/allow_word <term>` | admins | whitelist a term (brand names, reclaimed words) |
| `/reset_strikes <id>` or as a reply | admins | pardon a user |

**Policy.** Toxic ≥ τ → delete + strike (1: warning · 2: 10-minute mute · 3: ban). Spam ≥ τ → delete. Threats, hate and self-harm incitement are removed regardless of τ. Self-harm *risk* ("I want to kill myself") is **never punished**: the bot replies with a supportive message and sends a private alert to the chat admins (those who have pressed /start in the bot). Repeat offenders face a stricter τ (−0.10 per strike).

---

## How it works

```
 message ──► 1 Normalize ──► 2 ML model ─────┐
             NFKC, zero-width,   TF-IDF 1–3-grams │
             homoglyphs, leet,   LR + calibrated  ├─► 5 Fuse (noisy-OR) ──► verdict
             "f u c k"           SVM ensemble     │     probabilities, categories,
                          └────► 3 Rule layer ────┤     severity, reasons, evidence
                                 85 EN/RU/UK/ES/  │          │
                                 DE/FR detectors  │          ▼
                          └────► 4 Context guards ┘   6 Policy → ALLOW / REVIEW /
                                 negation, praise,        DELETE / ESCALATE (+ strikes)
                                 quoting, slang, sarcasm
```

1. **Normalization** — Unicode NFKC, hidden characters, Cyrillic/Greek look-alike letters inside Latin words (`fuсk`), leetspeak (`st00pid`), spaced letters (`f u c k`), bare links (`t.me/x`, `bit.ly/y`).
2. **Statistical model** — TF-IDF (1–3-grams, sublinear TF) + soft-voting ensemble of Logistic Regression and Platt-calibrated Linear SVM. Compositional litotes ("not smart enough") are bound into tokens so the model sees veiled insults. If the text has no vocabulary the model can use (Russian, Spanish …) the model is declared *blind* and is ignored instead of guessing.
3. **Rule layer** — explainable regex detectors with a weight each: threats, self-harm incitement/risk, identity hate and dog-whistles, sexual harassment, doxxing, phishing, scams, spam; plus sarcasm cues and algospeak (`unalive`, `sewer slide`).
4. **Context guards** — "you are **not** stupid", "don't call people idiots", "you're a genius!", "I hate this bug", "this movie was the shit" are *not* toxic. A sarcasm cue ("nice one genius", `/s`) cancels the praise guard. A guard covers only its own fragment: "you are not stupid, you are a worthless idiot" is still Toxic.
5. **Fusion** — evidence from rules and model is combined by noisy-OR into calibrated class probabilities.
6. **Policy** — verdict → action; per-user strike ladder; conversation context (last 3 messages) catches insults split over several messages.

Every verdict carries: label, confidence, probabilities (final and model-only), categories, severity, flags, human-readable reasons, highlighted evidence spans, and top token contributions of the logistic-regression model.

---

## Data

| Source | Use | Size |
|---|---|---|
| [Jigsaw Toxic Comment Classification](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) (Wikipedia talk page comments) | Normal / Toxic (any of toxic, severe_toxic, obscene, threat, insult, identity_hate) | 40 000 Normal (sampled) + 16 225 Toxic (all) |
| [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) | Spam | 653 unique spam messages |

After de-duplication: **56 878 messages**, stratified 80/20 split (seed 42).

| Split | Normal | Toxic | Spam | Total |
|---|---|---|---|---|
| Train | 32 000 | 12 980 | 522 | 45 502 |
| Test | 8 000 | 3 245 | 131 | 11 376 |

Plus 37 hand-written contrastive records (veiled insults vs. benign negations, antithetic praise, IQ praise) repeated ×8 in training.

---

## Benchmarks

### Model selection (held-out test set, N = 11 376)

| Model | Accuracy | Macro-F1 | Toxic F1 | Spam F1 | Latency |
|---|---|---|---|---|---|
| **Soft-voting (LR + calibrated SVM)** | **0.927** | **0.923** | 0.871 | 0.949 | 0.7 µs/doc¹ |
| Logistic Regression | 0.924 | 0.920 | 0.869 | 0.946 | 0.1 µs |
| Linear SVM | 0.924 | 0.920 | 0.864 | 0.949 | 0.1 µs |
| Calibrated Linear SVM | 0.924 | 0.912 | 0.862 | 0.927 | 0.5 µs |
| Multinomial NB | 0.901 | 0.869 | 0.825 | 0.851 | 0.2 µs |
| Complement NB | 0.891 | 0.856 | 0.827 | 0.821 | 0.1 µs |

¹ classifier only; the full pipeline (normalization + rules + model) runs at ≈ 1–2 ms per message.

### Full pipeline vs. model alone

| | Test set (Jigsaw + SMS, N = 11 376) | Dev stress suite (80, in-sample) | **Blind set (54, first contact)** |
|---|---|---|---|
| Model only | macro-F1 0.923 | 47.5 % | 59.3 % |
| **Hybrid pipeline** | macro-F1 0.909 | 100 % | **92.6 %** |

* The test set contains only English Wikipedia comments and English SMS, so it **cannot reward** the rule layer (no Russian, threats, phishing …). The small macro-F1 drop there comes from Spam precision (0.98 → 0.90) caused by links and phone numbers in Wikipedia comments, and from label noise in Jigsaw.
* The dev stress suite is *in-sample* (rules were written while looking at it). The **blind set** was written afterwards: hybrid 50/54 on first contact; three rule families were added after seeing the misses (now 53/54, kept as a regression test).
* Reproduce: `make eval` · `python src/benchmark_deck.py` → `reports/deck_metrics.json`.

---

## REST API

`GET /health` · `POST /predict` · `POST /predict/batch` (≤ 100) · `POST /moderate` · interactive docs at `/docs`.

```bash
curl -s localhost:8000/moderate -H 'content-type: application/json' \
  -d '{"text":"you are a worthless idiot","threshold":0.8,"context":[]}'
```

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

`context` takes earlier messages of the same author (≤ 5) to catch split insults.

---

## Teaching the system new slang

No retraining needed. Terms live in `data/custom_lexicon.json` and are hot-reloaded.

* UI → **About → Teach the engine new slang**
* Telegram → `/ban_word <term>` · `/allow_word <term>`
* Code → `get_pipeline().add_custom_term("term", "Toxic", 0.85)`

---

## Project layout

```
src/
  moderation.py      hybrid engine: normalize → model → rules → guards → fusion → policy
  lexicons.py        sarcasm, dog-whistles, algospeak, emoji, UK/ES/DE/FR lexicons
  preprocessing.py   NLP preprocessing for the model (contractions, litotes binding, lemmatization)
  features.py        TF-IDF + contrastive calibration records
  api.py             FastAPI service        app.py   Streamlit UI        telegram_bot.py   bot + strike engine
  evaluate_pipeline.py / benchmark_deck.py   evaluation scripts
  train_baseline.py / model_comparison.py    training & model selection (Weeks 7–9)
models/              serialized vectorizer + ensemble (+ metadata)
data/                raw & processed datasets, custom_lexicon.json
tests/               141 tests: API, bot, adversarial, multilingual, blind set, packaging, regressions
reports/ notebooks/  weekly deliverables (EDA → bot), figures, metrics
Dockerfile · docker-compose.yml · Makefile · .env.example
```

Retrain from scratch: `python src/download_data.py && python src/dataset.py && python src/run_preprocessing.py && python src/model_comparison.py`.

---

## Known limits (be honest with your moderators)

* **Sarcasm** is caught only through explicit cues; deadpan irony is not.
* **Context** is the author's last 3 messages, not the whole thread or the reply target.
* **Other languages** are routed to human review; lexicons for ES/DE/FR/UK are compact and should be reviewed by native speakers. Kazakh is not covered.
* **Unlisted slang / dog-whistles** rely on the English model until a moderator adds them.
* The model inherits Jigsaw's biases (identity terms, dialect) and SMS-Spam's skew: an e-mail address in an ordinary message can look like spam. Keep a human in the loop for `REVIEW` and bans.

## Roadmap

Multilingual transformer (XLM-R) fine-tuned on public multilingual toxicity data · reply-thread context · moderator feedback loop that retrains weekly · web dashboard for the review queue · bias audit across identity terms.

## License & credits

Academic project. Datasets: Jigsaw/Conversation AI (Kaggle), UCI SMS Spam Collection.
