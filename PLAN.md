# Project Development Plan: Automated Content Moderation

**Course:** Introduction to Natural Language Processing  
**Team Members:**
- Timur Kharitonov
- Danial Kairov

**Current Status:** Week 12 Completed $\rightarrow$ Proceeding to Week 13

---

## Project Roadmap

- [x] **Weeks 1–4: Problem Formulation & Architecture Definition**
  - Topic selection: "Automated Content Moderation".
  - Problem framing: challenges of manual content moderation at scale, latency, psychological toll on human moderators, and pipeline architectural design.
  - Approval of tech stack (Python, Scikit-learn, FastAPI, Streamlit, Telegram Bot API) and team formation (Timur Kharitonov, Danial Kairov).

- [x] **Week 5: Data Acquisition, Cleaning & Exploratory Data Analysis (EDA)**
  - Ingestion of the Jigsaw Toxic Comment Classification dataset from Kaggle.
  - Ingestion of supplementary spam corpus to form a 3-class classification framework: `Normal`, `Toxic`, and `Spam`.
  - Comprehensive exploratory data analysis (EDA), class balance assessment, textual length distributions, and lexical patterns.
  - Stratified dataset partitioning into Training (80%) and Test (20%) sets.

- [x] **Week 6: Text Preprocessing Pipeline**
  - Development of robust text cleaning and normalization pipelines:
    - Lowercasing, URL/HTML tag stripping, punctuation and special character handling.
    - Tokenization and stopword removal evaluation.
    - Stemming / lemmatization considerations for toxic and spam vocabulary preservation.
    - Sentiment-aware stopword policy preventing negation inversion (`not`, `no`, `never`).
    - Generation of preprocessed datasets (`train_cleaned.csv`, `test_cleaned.csv`).

- [x] **Week 7: Feature Engineering, Veiled Toxicity Mitigation & Baseline Model**
  - Feature extraction using TF-IDF with sublinear scaling and contextual N-gram expansion (`ngram_range=(1, 3)`).
  - **Supervisor Feedback Integration (Veiled Toxicity / Compositional Litotes):**
    - Handling euphemistic and negated positive insults (e.g., *"not smart enough"*, *"not very bright"*, *"lacks intelligence"*).
    - Sliding-window compositional litotes binding (`not_smart`, `not_smart_enough`, `veiled_insult_litotes`) and leetspeak demasking (`st00pid` $\rightarrow$ `stupid`).
    - Contrastive calibration pairing personal cognitive litotes (`Toxic`) against benign impersonal negations (`Normal`).
  - Training and serialisation of the class-weighted Logistic Regression baseline (`models/baseline_logreg.joblib`, `models/tfidf_vectorizer.joblib`), achieving **91.78% Macro F1**.

- [x] **Week 8: Baseline Diagnostic Evaluation & Qualitative Error Taxonomy**
  - Comprehensive out-of-sample evaluation on the 11,376 test partition:
    - Overall Accuracy: **92.34%**, Macro-averaged F1: **91.78%**, Macro ROC-AUC: **0.9811**.
  - Generation of absolute and normalized Confusion Matrices (`reports/figures/confusion_matrix.png`).
  - ROC and Precision-Recall curve analyses across all three classes (`reports/figures/roc_curves.png`, `reports/figures/precision_recall_curves.png`).
  - Diagnostic error audit of 871 misclassified instances (`reports/error_analysis.csv`):
    - Identified primary confusion between Normal $\leftrightarrow$ Toxic boundary (quotation of slurs, subtle sarcasm, novel misspellings).
    - Established qualitative 4-part linguistic error taxonomy directly motivating Week 9 alternative classifiers (Multinomial Naive Bayes, Linear SVM).

- [x] **Week 9: Alternative Model Exploration, Benchmarking & Production Model Selection**
  - Systematic training and hyperparameter tuning across 6 architectures:
    - Generative models: Multinomial Naive Bayes (Laplace $\alpha=0.1$), Complement Naive Bayes ($\alpha=0.5$).
    - Discriminative models: Logistic Regression baseline ($C=2.0$, balanced), Linear SVM ($C=1.0$, balanced).
    - Calibrated & Ensemble models: Calibrated Linear SVM (Platt scaling), Soft-Voting Meta-Ensemble.
  - Multi-metric benchmark on held-out test set ($N=11,376$):
    - **Winning Architecture:** Soft-Voting Ensemble (LR + Calibrated SVM) achieving peak **Macro F1 of 92.25%** and **Accuracy of 92.67%**, with a 25% reduction in false-positive censorship (346 vs 461 in baseline).
    - Latency benchmarking: Sub-microsecond inference (0.7 µs/doc, >1.4M msg/s).
    - Veiled toxicity stress-testing: 100% detection rate across litotes and obfuscated profanity.
  - Serialization of winning production model (`models/production_model.joblib`) and deployment metadata (`models/production_metadata.json`) ready for Week 10 FastAPI serving.

- [x] **Week 10: Production Web API Development & Microservice Serving**
  - Development of an asynchronous, high-throughput REST API using **FastAPI** (`src/api.py`).
  - Implementation of strict Pydantic data contracts (`PredictionRequest`, `BatchPredictionRequest`, `PredictionResponse`).
  - Implemented core production endpoints:
    - `POST /predict`: Single message real-time classification with confidence, class probabilities, and moderation flags.
    - `POST /predict/batch`: High-throughput vectorized batch classification (up to 100 messages simultaneously).
    - `GET /health`: Automated readiness and health probe for container orchestration.
    - `GET /docs`: Self-documenting OpenAPI (Swagger UI) interface.
  - Implemented asynchronous `lifespan` pre-warming eliminating cold-start latency, achieving median latency of **0.28 ms/req** (>2,000 req/s).
  - Built comprehensive test suite (`tests/test_api.py`) with 11 automated pytest integration tests passing at 100%.

- [x] **Week 11: Interactive User Interface (UI) & Demonstration Portal**
  - Development of a full-featured web demonstration studio using **Streamlit** (`src/app.py`).
  - Built 4 interactive analytical workspaces:
    - **Module 1 (Real-Time Analyzer):** Interactive single-message classification with quick diagnostic preset buttons (slurs, commercial spam, litotes *"not smart enough"*).
    - **Module 2 (Explainable AI / Token Attribution):** Local feature attribution breaking down semantic contributions of compounds (`not_smart_enough`, `veiled_insult_litotes`).
    - **Module 3 (Batch Moderation Simulator):** Multi-line and CSV batch processor with live charts, category distributions, and downloadable reports.
    - **Module 4 (Diagnostic Leaderboard & Architecture Blueprint):** Interactive benchmark viewer and end-to-end REST microservice integration diagram.
  - Configurable policy controls: Dynamic confidence threshold slider ($\tau$) and strict zero-tolerance toggle.
  - Generated academic notebook (`notebooks/07_ui_development_week11.ipynb`) and HTML report (`reports/07_ui_development_week11.html`).

- [x] **Week 12: Telegram Bot Integration, Moderation Engine & Contextual Praise Disambiguation**
  - **Telegram Bot Microservice & Group Moderation:**
    - Integrated the FastAPI prediction endpoint with an asynchronous Telegram Bot daemon (`src/telegram_bot.py`) with automatic fallback to local in-process model inference.
    - Implemented threshold-based automated action policies: `ALLOW` for safe messages, `WARN_DELETE` for toxic violations, and `SPAM_PURGE` for unsolicited spam links.
    - Built a progressive 3-strike escalation system: Strike 1 (Warning + deletion) $\rightarrow$ Strike 2 (Second warning + 10-minute temporary mute) $\rightarrow$ Strike 3 (Permanent group expulsion).
    - Implemented administrative commands: `/start`, `/help`, `/status`, `/stats`, `/test <query>`, `/set_threshold <tau>`, `/reset_strikes <user_id>`.
  - **Linguistic Boundary Refinement (Contextual Praise & Spurious Bias Mitigation):**
    - **Issue A: Antithetical Compliments & Corrective Re-evaluation:**
      - Resolved false-positive toxicity on rhetorical antithesis (e.g., *"u are not smart, u are genius"*, *"you are not good, you are phenomenal"*).
      - Implemented clause-boundary contrastive parsing detecting corrective superlatives (`genius`, `brilliant`, `phenomenal`, `gorgeous`), suppressing `veiled_insult_litotes` and binding `antithetical_compliment`, routing compliments to `Normal` with 94.0% confidence.
    - **Issue B: Spurious Correlation & Cognitive Affirmation Disambiguation ("IQ" Praise):**
      - Resolved false-positive toxicity on intellectual compliments (e.g., *"your IQ is high"*, *"you have a high IQ"*, *"impressive IQ"*).
      - Neutralized dataset bias where "IQ" co-occurred primarily with insults in web comments. Implemented symmetric cognitive praise binding (`high_iq`, `cognitive_praise`), offsetting pronoun penalties and ensuring compliments classify reliably as `Normal` (87.4% confidence), while genuine insults (*"low IQ idiot"*, *"your IQ is low"*) remain 100% blocked as `Toxic`.
  - **Testing & Academic Deliverables:**
    - Comprehensive unit & integration test suite (`tests/test_telegram_bot.py`) passing at 100% (18/18 total project tests passing across bot and API).
    - Executed academic notebook (`notebooks/08_telegram_bot_week12.ipynb`) and exported standalone report (`reports/08_telegram_bot_week12.html`).
    - Integrated live Telegram moderation simulation tab and diagnostic presets into Streamlit UI (`src/app.py`).

- [~] **Week 13 (in progress): Hybrid Moderation Engine, Out-of-Distribution Testing & UI Redesign**
  - New shared engine `src/moderation.py` (ML model + EN/RU rule layer + context guards) used by API, bot and UI.
  - New categories: threats, self-harm incitement/risk, identity hate, sexual harassment, doxxing, phishing, crypto/promo spam, flooding; obfuscation (homoglyphs, leetspeak, spaced letters); Russian.
  - Fixed: Russian text was silently classified as Spam; bot never reached the API (wrong response keys); mute/ban were announced but not enforced.
  - Adversarial regression suite `tests/test_adversarial.py` (74 tests total passing); `src/evaluate_pipeline.py` compares model-only vs hybrid.
  - Redesigned minimal Streamlit UI (`src/app.py`): Analyze / Batch / Chat simulator / About.
  - Closed the documented limits (`src/lexicons.py`): sarcasm cues, dog-whistles/algospeak/emoji threats, Ukrainian/Spanish/German/French lexicons, unsupported-language routing to human review, conversation context (split insults, repeat-offender threshold), and a runtime-editable lexicon (`data/custom_lexicon.json`, UI + `/ban_word`, `/allow_word`). 113 tests passing.

- [ ] **Week 13: End-to-End Testing & Future Roadmap**
  - End-to-end integration testing across the full pipeline on out-of-distribution messages.
  - Strategic documentation for future milestones (multilingual adaptation, contextual conversational history, transfer learning via fine-tuned Transformer / BERT architectures).

- [ ] **Week 14: Final Project Delivery & Viva Preparation**
  - Final project report compilation, code documentation, and presentation preparation.
  - Demonstration of operational impact: reducing manual moderation overhead and cultivating safe online conversational environments.
