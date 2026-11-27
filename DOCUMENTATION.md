# Moderation Studio — техническая документация

Система модерации сообщений в реальном времени: классы **Normal / Toxic / Spam**, объяснение решения, действие.
Интерфейсы: REST API, веб-UI, Telegram-бот. Все три используют один движок `src/moderation.py`.
Курс Introduction to NLP · Timur Kharitonov, Danial Kairov.
Цифры проверены по коду и артефактам репозитория 27.11.2026.

## Содержание

1. [Обзор и архитектура](#1-обзор-и-архитектура)
2. [Стек и библиотеки](#2-стек-и-библиотеки)
3. [Установка и запуск](#3-установка-и-запуск)
4. [Данные](#4-данные)
5. [Предобработка для модели](#5-предобработка-для-модели)
6. [Признаки TF-IDF](#6-признаки-tf-idf)
7. [Обучение и выбор модели](#7-обучение-и-выбор-модели)
8. [Гибридный движок](#8-гибридный-движок)
9. [REST API](#9-rest-api)
10. [Веб-интерфейс](#10-веб-интерфейс)
11. [Telegram-бот](#11-telegram-бот)
12. [Бенчмарки](#12-бенчмарки)
13. [Тесты](#13-тесты)
14. [Docker](#14-docker)
15. [Безопасность и приватность](#15-безопасность-и-приватность)
16. [Известные дефекты и ограничения](#16-известные-дефекты-и-ограничения)
17. [Решение проблем](#17-решение-проблем)
18. [Расширение системы](#18-расширение-системы)
19. [Структура репозитория](#19-структура-репозитория)

---

## 1. Обзор и архитектура

| Вход | Выход |
|---|---|
| Текст (обрезается до 10 000 символов) + опционально предыдущие сообщения автора | Класс, уверенность, вероятности, категории, severity, флаги, причины, подсвеченные фрагменты, вклад токенов, действие |

```
text ─► normalize_text ─┬─► TextPreprocessor ─► TF-IDF ─► VotingClassifier ─┐
                        ├─► detect_language  (может объявить модель «слепой»)│
                        ├─► 85 regex-правил + custom lexicon ─► dedupe ─────┤
                        └─► context guards + структурные сигналы ───────────┤
                                                                            ▼
                                  noisy-OR fusion ─► Verdict ─► decide_action(τ)
```

Зачем гибрид: обучающие данные (Википедия + SMS) на английском и почти не содержат угроз, фишинга, ссылочного спама и других языков. Модель даёт статистику по английскому тексту, правила закрывают остальные категории и объясняют решение, guards снижают ложные срабатывания.

| Модуль | Назначение |
|---|---|
| `src/moderation.py` | нормализация, язык, правила, guards, fusion, политика |
| `src/lexicons.py` | сарказм, dog-whistles, algospeak, emoji, UK/ES/DE/FR |
| `src/preprocessing.py` | NLP-предобработка для модели |
| `src/features.py` | TF-IDF и контрастные примеры |
| `src/download_data.py`, `dataset.py`, `run_preprocessing.py` | загрузка, сборка, очистка данных |
| `src/train_baseline.py`, `model_comparison.py` | обучение и выбор модели |
| `src/eda.py`, `evaluation.py`, `evaluate_pipeline.py`, `benchmark_deck.py` | анализ и метрики |
| `src/api.py`, `app.py`, `telegram_bot.py` | интерфейсы |

---

## 2. Стек и библиотеки

Проверенное окружение: **Python 3.13.2**, macOS. Docker-образ использует Python 3.12.

| Библиотека | Проверенная версия | Для чего |
|---|---|---|
| scikit-learn | 1.9.1 | `TfidfVectorizer`, `LogisticRegression`, `LinearSVC`, `CalibratedClassifierCV`, `VotingClassifier`, Naive Bayes, метрики, split |
| numpy / scipy | 2.5.3 / 1.18.1 | массивы, разреженные матрицы |
| pandas | 3.0.6 | CSV и таблицы |
| joblib | 1.6.0 | сохранение и загрузка моделей |
| nltk | 3.10.3 | стоп-слова, `WordNetLemmatizer` (данные лежат в `nltk_data/`) |
| fastapi / uvicorn / pydantic | 0.162.0 / 0.54.0 / 2.14.2 | REST API, валидация |
| httpx | 0.28.1 | клиент бот → API |
| streamlit | 1.67.0 | веб-UI |
| python-telegram-bot | 22.8 | Telegram-бот |
| matplotlib / seaborn | 3.11.2 / 0.13.2 | графики |
| jupyter | 1.1.1 | ноутбуки |
| kagglehub | 1.0.2 | скачивание датасетов |
| pytest | 9.2.0 | тесты |

Стандартная библиотека: `re`, `unicodedata`, `html`, `json`, `asyncio`, `dataclasses`.

| Файл зависимостей | Состав |
|---|---|
| `requirements-runtime.txt` | только для запуска продукта (API, UI, бот) |
| `requirements.txt` | обучение и EDA (включая `nltk`, `joblib`); `kaggle`, `requests`, `tqdm` указаны, но в `src/` напрямую не импортируются |

Версии заданы только нижней границей (`>=`), нижние границы не проверялись. Модели сериализованы на scikit-learn **1.9.1**: на другой версии загрузка `.joblib` может дать предупреждения или упасть.

---

## 3. Установка и запуск

### 3.1 Локально

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements-runtime.txt pytest
```

Для обучения и ноутбуков дополнительно:

```bash
pip install -r requirements.txt
```

То же одной командой: `make install`.

Модели уже лежат в `models/`, обучать для запуска не нужно.

### 3.2 Команды

| Команда | Действие | Адрес |
|---|---|---|
| `make ui` | веб-интерфейс | http://localhost:8501 |
| `make api` | REST API | http://localhost:8000/docs |
| `make bot` | Telegram-бот (нужен токен) | — |
| `make simulate` | сценарий бота без токена | терминал |
| `make test` | 141 тест | — |
| `make eval` | модель против гибрида на тесте | `reports/pipeline_evaluation.json` |
| `make deck` | пересборка презентации (см. 19) | `docs/Moderation_Studio.pptx` |
| `make docker-up` / `make docker-bot` | контейнеры | 8000, 8501 |
| `make install` | venv + оба файла зависимостей + pytest | — |

CLI движка:

```bash
.venv/bin/python -m src.moderation "you are an idiot" "Привет, как дела?"
```

### 3.3 Переменные окружения (`.env`, шаблон `.env.example`)

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | пусто | токен BotFather. Без него `telegram_bot.py` запускает симуляцию |
| `ADMIN_USER_IDS` | пусто | числовые Telegram id владельцев бота через запятую (11.2) |
| `MODERATION_THRESHOLD` | `0.80` | порог τ для бота |
| `MODERATION_API_URL` | пусто | если задан, бот обращается к API, при ошибке считает локально |

`.env` читает только бот (собственный мини-загрузчик; уже заданные переменные окружения имеют приоритет). `.env` в `.gitignore`.

---

## 4. Данные

### 4.1 Источники

| Датасет | Kaggle id в коде | Сырые строки | Использование |
|---|---|---|---|
| [Jigsaw Toxic Comment](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) (комментарии Wikipedia talk) | `julian3833/jigsaw-toxic-comment-classification-challenge` | `train.csv`: 159 571 | Normal, Toxic |
| [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) | `uciml/sms-spam-collection-dataset` | 5 572 (ham 4 825, spam 747) | только spam |

Метки Jigsaw (многометочные, в скобках число положительных): `toxic` 15 294, `severe_toxic` 1 595, `obscene` 8 449, `threat` 478, `insult` 7 877, `identity_hate` 1 405.

### 4.2 Сборка (`src/dataset.py`)

1. **Toxic** = хотя бы одна из шести меток равна 1 → 16 225. Остальные 143 346 → Normal.
2. Даунсэмплинг: Normal до 40 000 (`random_state=42`); лимит Toxic 40 000 не достигается.
3. Из SMS берутся строки `v1 == "spam"` (колонка `v2`, кодировка latin-1).
4. Объединение, удаление пустых и точных дубликатов текста: спам 747 → **653**. Итого **56 878**.
5. Стратифицированный split 80/20, `random_state=42`.

| Split | Normal | Toxic | Spam | Всего |
|---|---|---|---|---|
| train | 32 000 | 12 980 | 522 | 45 502 |
| test | 8 000 | 3 245 | 131 | 11 376 |

Jigsaw `test.csv` и `test_labels.csv` лежат в `data/raw/`, но не используются.

### 4.3 Файлы

| Файл | Колонки |
|---|---|
| `data/raw/train.csv` | `id, comment_text`, 6 меток |
| `data/raw/spam_spam.csv` | `v1, v2, …` |
| `data/processed/{train,test}.csv` | `text, label` |
| `data/processed/{train,test}_cleaned.csv` | `text, label, cleaned_text` (пустой результат → `<EMPTY>`, 19 строк в train) |
| `data/custom_lexicon.json` | словарь модератора (8.9) |

### 4.4 EDA (train, `src/eda.py`)

| Класс | Слов: среднее / медиана / макс. | Символов: среднее / медиана / макс. |
|---|---|---|
| Normal | 68.0 / 37 / 1000 | 398.9 / 214 / 5000 |
| Toxic | 53.1 / 23 / 1411 | 304.9 / 129 / 5000 |
| Spam | 23.8 / 25 / 35 | 138.1 / 149 / 224 |

Следствия: дисбаланс (Spam ≈ 1.1 %); спам берётся из другого домена (SMS), поэтому модель частично различает источник, а не только содержание. Графики: `reports/figures/`.

---

## 5. Предобработка для модели

`TextPreprocessor(lemmatize=True, preserve_negations=True, resolve_veiled_toxicity=True)` — одна конфигурация при обучении и инференсе.

| # | Шаг | Детали |
|---|---|---|
| 1 | HTML | unescape, удаление `<.*?>` |
| 2 | URL | `https?://…`, `www.…` → `<URL>` (далее токен `url`) |
| 3 | Деобфускация | 9 regex: `f**k`, `sh!t`, `b1tch`, `a$$`, `st00pid`, `id10t`, `m0ron`, `d*mb`, `r3t4rd` |
| 4 | Сокращения | словарь из 66 пар: `don't→do not`, `u→you`, `ur→your`, `pls→please` |
| 5 | Нижний регистр | |
| 6 | Удлинения | 3+ одинаковых символа → 2 (`sooooo→soo`) |
| 7 | Пунктуация, пробелы | удаление |
| 8 | Токенизация | `\b[a-zA-Z_]{2,}\b`: цифры, однобуквенные и нелатинские слова отбрасываются |
| 9 | Стоп-слова | NLTK english **минус 43 защищённых**: отрицания (`not, no, never…`), усилители и ослабители (`enough, very, too, hardly, barely, less…`), `you, your, yours, yourself, yourselves`. Есть встроенный запасной список |
| 10 | Лемматизация | WordNet (как существительные) |
| 11 | Маркеры скрытой токсичности | ниже |

### Литоты и антитеза (самая нетривиальная часть)

Проблема: в «you are **not smart** enough» нет бранных слов, а униграмма `smart` тянет к Normal. Решение — добавить составные токены, которые TF-IDF видит как отдельные признаки.

| Условие | Добавляемые токены |
|---|---|
| Похвала интеллекту (`high IQ`, `IQ is very high`; 3 regex) | `high_iq`, `cognitive_praise` |
| Отрицание (`not, never, hardly, lack…`) + в пределах 3 следующих токенов позитивное качество (34 слова: `smart, bright, logic, sense, iq…`) | `not_<качество>`; если дальше `enough` — ещё `not_<качество>_enough` |
| То же или идиома (`room temperature iq`, `not the sharpest`, `waste of space`, `brain dead`) | `veiled_insult_litotes` |
| Есть отрицание и суперлатив (`genius, brilliant, phenomenal…`) без `enough` | вместо перечисленного: `antithetical_compliment`, `corrective_praise` |

```
Honestly, you are not smart enough to understand this.
→ honestly you not smart enough understand not_smart not_smart_enough veiled_insult_litotes
u are not smart, u are genius
→ … antithetical_compliment corrective_praise
```

Особенность лемматизатора: `ass → as`, `sms → sm`. Поэтому токен `as` имеет большой вес Toxic: обычное `as` удаляется раньше как стоп-слово, и в признаках остаётся только бывшее `ass`.

---

## 6. Признаки TF-IDF

`build_tfidf_vectorizer()` (`src/features.py`):

| Параметр | Значение | Причина |
|---|---|---|
| `ngram_range` | (1, 3) | ловит `not smart`, `not smart enough` |
| `max_features` | 50 000 | размер словаря |
| `min_df` / `max_df` | 2 / 0.95 | отсечение уникальных и вездесущих n-грамм |
| `sublinear_tf` | True | tf → 1 + ln(tf), гасит повторы (flood) |
| `token_pattern` | `\b[a-zA-Z_]{2,}\b` | `_` сохраняет составные маркеры |
| `norm`, `smooth_idf` | l2, True | idf = ln((1+n)/(1+df)) + 1 |

Фактический словарь: 15 510 униграмм, 26 482 биграммы, 8 008 триграмм.

### Контрастные калибровочные примеры

В Википедии мало скрытых оскорблений, поэтому к train добавлены ручные фразы, каждая повторена 8 раз (чтобы пройти `min_df` и получить вес):

* **17 Toxic**: «you are not smart enough to participate here», «you have a room temperature iq and zero logic»…
* **20 Normal**: нейтральные отрицания («this article is not long enough…»), антитезы («u are not smart u are genius»), похвала («your iq is high…»).

Итого 37 уникальных фраз, +296 строк. Обучающая выборка: **45 798** (Normal 32 160, Toxic 13 116, Spam 522). Тестовая выборка не изменяется.

---

## 7. Обучение и выбор модели

### 7.1 Кандидаты (гиперпараметры фиксированы, перебора и cross-validation нет)

| Модель | Параметры |
|---|---|
| Multinomial NB | `alpha=0.1` |
| Complement NB | `alpha=0.5` |
| Logistic Regression | `C=2.0, class_weight='balanced', max_iter=1000, random_state=42` |
| Linear SVM | `C=1.0, class_weight='balanced', random_state=42` |
| Calibrated Linear SVM | `CalibratedClassifierCV(LinearSVC, method='sigmoid', cv=3)` |
| **Soft-Voting (LR + Calibrated SVM)** | `voting='soft'`, равные веса |

### 7.2 Математика победителя

* Веса классов: `w_c = N / (3·n_c)` → Normal ≈ 0.475, Toxic ≈ 1.164, Spam ≈ 29.2.
* LR: L2-регуляризованная softmax-регрессия.
* LinearSVC не выдаёт вероятности. Калибровка Платта: `P = 1 / (1 + exp(A·f(x) + B))`, где A и B подбираются на отложенном фолде; 3 фолда дают 3 калиброванные модели, их ответы усредняются и нормируются по классам.
* Soft voting: `P = (P_LR + P_SVM) / 2`.

### 7.3 Результаты (test, N = 11 376, `reports/model_comparison.csv`)

| Модель | Acc | Macro F1 | Wtd F1 | F1 N / T / S | FP N→T | FN T→N | Train, с | µs/док |
|---|---|---|---|---|---|---|---|---|
| **Soft-Voting** | **0.9270** | **0.9228** | 0.9266 | .949 / .871 / .949 | 341 | 476 | 2.28 | 0.7 |
| Logistic Regression | 0.9239 | 0.9205 | 0.9241 | .946 / .869 / .946 | 458 | 394 | 1.28 | 0.1 |
| Linear SVM | 0.9235 | 0.9197 | 0.9229 | .946 / .864 / .949 | 345 | 512 | 0.69 | 0.1 |
| Calibrated SVM | 0.9237 | 0.9121 | 0.9226 | .947 / .862 / .927 | 283 | 567 | 1.24 | 0.5 |
| Multinomial NB | 0.9009 | 0.8691 | 0.8999 | .931 / .825 / .851 | 443 | 649 | 0.07 | 0.2 |
| Complement NB | 0.8914 | 0.8563 | 0.8930 | .921 / .827 / .821 | 780 | 405 | 0.06 | 0.1 |

µs/док — только `predict` по готовым признакам, без предобработки.

**Почему ансамбль:** лучший Macro F1, даёт вероятности (нужны порогу и fusion), на 117 меньше ложных обвинений, чем LR (341 против 458, −25 %). Цена: пропусков Toxic на 82 больше (476 против 394). Победитель задан в коде явно (`winner_name`).

### 7.4 Что выучила модель (топ-веса LR)

| Класс | Токены |
|---|---|
| Toxic | fuck 11.46, fucking 9.22, stupid 8.87, shit 8.63, idiot 8.48, suck 7.22, as 7.09, bullshit 6.58 |
| Spam | txt 7.42, call 7.32, free 5.50, text 4.96, send 4.88, sm 4.74, mobile 4.59, tone 4.35 |
| Normal | not 3.46, article 3.21, talk 3.16, thanks 3.01, source 2.69, thank 2.51, redirect 2.38 |

Видны доменные смещения: Normal — лексика Википедии, Spam — SMS.

### 7.5 Ошибки baseline

`reports/error_analysis.csv` (снимок недели 8, только LR): 871 ошибка — Normal→Toxic 461, Toxic→Normal 394, Normal→Spam 6, Spam→Normal 6, прочие 4. ROC/PR-кривые и матрица ошибок: `reports/figures/`.

### 7.6 Артефакты

| Файл | Содержимое |
|---|---|
| `models/tfidf_vectorizer.joblib` (2.1 МБ) | векторизатор |
| `models/production_model.joblib` (4.8 МБ) | VotingClassifier, классы `Normal, Spam, Toxic` |
| `models/baseline_logreg.joblib` (1.2 МБ) | запасная модель, если нет production |
| `models/production_metadata.json` | имя, дата (2026-11-16), метрики, конфигурация |

### 7.7 Воспроизведение с нуля

Порядок важен: `model_comparison.py` **переиспользует существующий** `tfidf_vectorizer.joblib`. Новый векторизатор создаёт `train_baseline.py`. Команды перезаписывают `data/processed`, `models`, `reports`. Для скачивания может понадобиться авторизация Kaggle; вручную файлы кладутся как `data/raw/train.csv` и `data/raw/spam_spam.csv`.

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

```bash
python src/evaluate_pipeline.py
```

```bash
python src/benchmark_deck.py
```

Дополнительно: `python src/eda.py`, `python src/evaluation.py`.

Проверка воспроизводимости (во временный каталог): split совпал с сохранённым, ансамбль дал те же Acc 0.927039 и Macro F1 0.922792; у остальных моделей расхождения в 3-м знаке; очищенный текст теста совпал в 11 323 из 11 376 строк. Время: сборка ≈ 1 с, предобработка ≈ 12 с, обучение ≈ 15 с.

---

## 8. Гибридный движок

`ModerationPipeline.analyze(text, context=None)` и `analyze_batch(texts)` возвращают `Verdict`. `get_pipeline()` — singleton.

### 8.1 Нормализация (`normalize_text`)

1. Unicode NFKC; удаление zero-width и управляющих символов; унификация кавычек и тире.
2. Разрядка: 4+ латинских букв через `пробел . - _ *` склеиваются, только если слово в списке (`fuck, shit, bitch, cunt, idiot, stupid, moron, scam, free, crypto, casino…`).
3. Гомоглифы в словах со смешанными алфавитами: греческие → латиница; кириллица ↔ латиница в сторону преобладающего (`fuсk` с кириллической `с` → `fuck`).
4. Внутренний leet (`0 1 3 4 5 7 @ $`): только внутри слова между буквами/цифрами, длина ≥ 3, букв ≥ 2 и ≥ 60 % (`st00pid → stoopid`).

Только на входе модели «голые» домены (`t.me/x`, `bit.ly/y`) заменяются на ссылку, чтобы стать токеном `url`.

### 8.2 Определение языка (`detect_language`)

| Условие по порядку | Результат |
|---|---|
| Преобладает арабское, иврит, индийское, тайское, японское, китайское, корейское письмо (≥ 2 символа) | `unsupported` |
| Нет латиницы и кириллицы | `other` |
| Кириллица > 60 % | `uk` при `іїєґ`, иначе `ru` |
| Латиница ≤ 60 % | `mixed` |
| Меньше 3 слов | `en` |
| Доля стоп-слов en ≥ max(0.08, лучший − 0.02) | `en` |
| Лучший (es/de/fr) ≥ 0.15 | `es` / `de` / `fr` |
| ≥ 5 слов и en < 0.05 | `latin_unknown` → `en`, если ≥ 70 % слов в словаре модели, иначе `unsupported` |

**Слепая модель**: если в тексте нет ни одного признака из словаря **или** язык `ru/uk/es/de/fr`, ответ модели игнорируется и берётся prior `Normal 0.80, Toxic 0.13, Spam 0.07`. Решают правила. Без этого английская модель дала бы произвольный ответ на чужом языке. `unsupported` при длине ≥ 8 ставит флаг `unsupported_language`.

### 8.3 Правила

85 штук: 64 Toxic, 19 Spam, 2 только флага; 33 severe. Все правила применяются к **любому** сообщению независимо от языка (без учёта регистра, `ё → е`). Формат: `id (вес)`, **S** — severe: не ослабляется guards и всегда удаляется.

| Группа | Правила |
|---|---|
| Угрозы EN/RU | threat_en_1 (.97 S), threat_en_2 (.95 S), threat_en_3 (.90 S), threat_ru (.96 S) |
| Подстрекательство к суициду | selfharm_incite_en (.97 S), selfharm_incite_ru (.97 S) |
| Риск самоповреждения (флаг) | selfharm_risk_en, selfharm_risk_ru |
| Ненависть EN | slur_en (.90 S), hate_group_pred (.92 S), hate_group_violence (.96 S), hate_gender (.80 S), hate_goback (.85 S) |
| Ненависть RU | hate_ru_slur (.90 S), hate_ru_group (.92 S), hate_ru_group_dash (.90 S) |
| Домогательства | sexual_en (.90), sexual_ru (.90) |
| Доксинг | dox_en (.88 S), dox_ru (.90 S) |
| Оскорбления EN | fuck_you (.96), insult_directed_en (.90), insult_reverse_en (.85), insult_3p_en (.60), insult_strong_bare_en (.60), insult_weak_bare_en (.20) |
| Брань EN | profane_hard_en (.82), profane_masked (.75), profane_soft_en (.45) |
| Брань RU | ru_nahuy (.95), insult_directed_ru (.92), mat_ru (.80), insult_strong_ru (.75), insult_weak_ru (.30) |
| Сарказм | sarcasm_marker (.70), sarcasm_praise_en (.62), sarcasm_ru (.62), sarcasm_dismissive_en (.50) |
| Dog-whistles | dogwhistle_nazi (.90 S), dogwhistle_echo (.88 S), dogwhistle_ru (.88 S), dogwhistle_conspiracy (.80 S) |
| Algospeak | algospeak_selfharm (.93 S), algospeak_slur (.85 S), algospeak_sexual (.70) |
| Emoji | emoji_threat (.88 S), emoji_kys (.85 S), emoji_gesture (.55) |
| Украинский | uk_threat (.96 S), uk_directed (.93), uk_insult (.82), uk_spam (.68) |
| Испанский | es_threat (.97 S), es_directed (.93), es_hate (.90 S), es_insult_strong (.78), es_profane_soft (.45), es_spam (.68), es_spam_voseo (.68) |
| Немецкий | de_threat (.97 S), de_directed (.93), de_hate (.90 S), de_insult_strong (.78), de_profane_soft (.45), de_spam (.68), de_spam_free (.68) |
| Французский | fr_threat (.97 S), fr_directed (.93), fr_hate (.90 S), fr_insult_strong (.78), fr_profane_soft (.45), fr_spam (.68) |
| Спам: ссылки | spam_invite (.62), spam_shortener (.55), spam_tld (.40), spam_url (.35) |
| Спам: промо EN | spam_money_en (.70), spam_prize_en (.70), spam_crypto (.55), spam_gambling (.45), spam_cta_en (.35) |
| Спам: прочее | spam_phishing (.75, EN+RU), spam_adult (.70), spam_ru_money (.70), spam_ru_promo (.62) |

Приёмы: толерантность к удлинениям (`f+u+c+k+`); различие «оскорбление с адресатом» (0.90) и «негативное слово без адресата» (0.20); один URL сам по себе слаб (0.35), чтобы ссылка на документацию не считалась спамом.

**Dedupe:** из совпадений одной категории, полностью накрытых более сильным, остаётся сильное; повторные `spam_url` считаются один раз.

### 8.4 Context guards

| Guard | Пример | Множитель правил | Множитель Toxic модели |
|---|---|---|---|
| Отрицание | you are **not** stupid / ты не дурак | 0.15 | 0.20 |
| Метаречь, цитирование | don't call people idiots | 0.20 | 0.25 |
| Похвала (отключается при сарказме) | you're a genius | 0.35 | 0.25 |
| Сленг без адресата | this movie was the shit; I hate this bug | 0.25 | 0.25 |
| Риск самоповреждения | I want to kill myself | — | 0.10 |

**Каждый guard действует только на свой фрагмент**, иначе безобидная часть сообщения «отмывает» оскорбление:

1. Для каждого guard берутся позиции всех совпадений (конец дотягивается до границы слова).
2. Toxic-правило ослабляется, только если **его последнее слово** внутри такого фрагмента и правило не severe. Остальные сохраняют полный вес.
3. Модель ослабляется, только если вне фрагментов не осталось токсичности: нет непокрытого Toxic-правила с весом ≥ 0.3 **и** модель на тексте с вырезанными фрагментами даёт Toxic < 0.8.
4. При нескольких guards берётся минимальный множитель.

| Сообщение | Итог |
|---|---|
| you are not stupid | Normal |
| you are not stupid, **you are a worthless idiot** | Toxic |
| great job, **you worthless idiot** | Toxic |

`m` не применяется при severe-совпадении.

### 8.5 Структурные сигналы

| Сигнал | Условие | Эффект |
|---|---|---|
| `shouting` | ≥ 12 букв, > 70 % заглавных | флаг; при сильном спаме +`spam_caps` 0.30 |
| `flooding` | символ 15+ раз или слово 6+ раз | флаг; при сильном спаме +0.25 |
| emoji flood | ≥ 10 emoji и сильный спам | +0.25 |
| `pii_exposure` | телефон (9–15 цифр, не годы, не в URL) или e-mail | флаг; рядом `call/text/whatsapp/пиши…` и нет сильной токсичности → `spam_contact` 0.45 |
| `veiled_litotes` | есть маркер литоты и модель Toxic > 0.4 | +0.35 |

«Сильный спам» = spam-правило с весом ≥ 0.5.

### 8.6 Fusion (noisy-OR)

```
p = prior (если слепая) или P_model
если guard разрешён (8.4) и нет severe:  lost = p_T·(1−m);  p_T −= lost;  p_N += lost
w_T = 1 − Π(1−w_i) по Toxic-правилам;  w_S аналогично
T = 1 − (1−p_T)(1−w_T)
S = 1 − (1−p_S)(1−w_S)
N = p_N (1−w_T)(1−w_S)
нормировка к сумме 1;  label = argmax
```

Свойство: независимые слабые улики складываются, но вероятность не превышает 1. Это эвристика, а не статистически откалиброванная вероятность.

**Пример 1** — `Join t.me/earnfast and make $500/day`. Модель: N .8509, S .1304, T .0188 (ошибается). Правила: `spam_invite` .62, `spam_money_en` .70 → w_S = 1 − .38·.30 = .886. S = .901, T = .019, N = .097 → после нормировки **Spam .886**.

**Пример 2** — `you are not stupid`. Модель: T .9996. Guard отрицания: p_T = .1999, p_N = .7999; правило .90·.15 = .135. Итог: **Normal .692**, T .308.

| Сообщение | Модель | Итог |
|---|---|---|
| Oh wow, nice one genius | T .55 | Toxic .827 (сарказм) |
| ты тупой урод | слепая | Toxic .920 |
| I want to kill myself | T .97 | Normal .898 + `self_harm_risk` → ESCALATE |
| Honestly, you are not smart enough… | T .81 | Toxic .874 (литота) |
| 你好，今天天气很好 | слепая | Normal .80 + `unsupported_language` → REVIEW |

### 8.7 Категории, severity, объяснимость

* Категории: от совпадений итогового класса (или severe) с весом ≥ 0.3; veiled — всегда. Если правил нет — `toxicity_model` / `spam_model`. У Normal категорий нет.
* Список: `threat, self_harm_incitement, self_harm_risk, identity_hate, sexual_harassment, doxxing, insult, profanity, veiled_insult, sarcasm, split_message, spam_link, spam_promo, spam_adult, phishing, flood, toxicity_model, spam_model`.

| Severity | Toxic | Spam |
|---|---|---|
| critical | есть severe-правило | — |
| high | conf ≥ 0.9 | conf ≥ 0.9 |
| medium | conf ≥ 0.7 | conf ≥ 0.7 |
| low | иначе | иначе |

Для Normal с флагами: `medium` при self-harm risk, иначе `low`; без флагов `none`.

* Причины: по одной на категорию, самая сильная первой.
* Фрагменты (`evidence`): позиции в **нормализованном** тексте.
* `top_tokens`: до 8 признаков, вклад = `tfidf × коэффициент LR` (объясняет LR-часть ансамбля).

Поля `Verdict`: `text, normalized_text, cleaned_text, language, label, confidence, probabilities, model_probabilities, model_blind, categories, severity, flags, reasons, evidence, guards, top_tokens, latency_ms`; свойство `is_flagged`.

### 8.8 Контекст диалога (разбитые сообщения)

Если сообщение само по себе Normal и передан `context` (берутся 3 последних):

1. анализируется склейка «контекст + сообщение»;
2. принимается, только если результат Toxic/Spam с conf ≥ 0.85 **и** совпадение с весом ≥ 0.5 пересекает границу между контекстом и новым сообщением.

`context=["watch your"]`, `text="back"` → Toxic .95, `threat, split_message`. Условие пересечения не наказывает человека за старое сообщение.

### 8.9 Пользовательский словарь

`data/custom_lexicon.json`, перечитывается при изменении файла (проверка mtime перед каждым анализом).

```json
{"toxic": [{"term": "zorblat", "weight": 0.85, "category": "insult", "severe": false}],
 "spam": [], "allow": []}
```

Методы: `add_custom_term(term, label, weight, category, severe)`, `add_allow_term`, `remove_custom_term`, `custom_lexicon()`. Вес ограничен 0.05–0.99; фраза ищется по границам слов. `allow` отключает только совпадение, **фрагмент которого целиком равен** термину, и не влияет на модель (см. 16).

### 8.10 Политика (`decide_action(verdict, τ=0.8)`)

| Условие по порядку | Действие |
|---|---|
| `self_harm_risk` и Normal | `ESCALATE` |
| Normal + `pii_exposure` или `unsupported_language` | `REVIEW` |
| Normal | `ALLOW` |
| conf ≥ τ или severity critical | `DELETE` |
| иначе | `REVIEW` |

---

## 9. REST API

`make api`; Swagger: `/docs`. Модель загружается и прогревается при старте.

| Метод | Назначение |
|---|---|
| `GET /` | информация о сервисе |
| `GET /health` | `status, model_loaded, model_name, target_classes, features_dimension, uptime_seconds` |
| `POST /predict` | краткий вердикт |
| `POST /moderate` | полный вердикт + `action_reason` |
| `POST /predict/batch` | пакет (без контекста) |

| Поле запроса | Ограничения |
|---|---|
| `text` | 1–10 000 символов, не из одних пробелов |
| `threshold` | 0.50–0.99, по умолчанию 0.8; влияет только на `action` |
| `context` | до 5 строк, старые первыми; используются 3 |
| `texts` (batch) | 1–100 строк |

Ответ `/predict`: `text, label, confidence, probabilities, is_flagged, latency_ms, categories, severity, reasons, cleaned_text, action`.
`/moderate` добавляет: `language, flags, model_blind, model_probabilities, evidence, guards, top_tokens, normalized_text, action_reason`.
Ошибки: 422 — валидация, 503 — модель не загружена.

```bash
curl -s localhost:8000/moderate -H 'content-type: application/json' -d '{"text":"you are a worthless idiot","threshold":0.8,"context":[]}'
```

```json
{"label": "Toxic", "confidence": 0.9991, "action": "DELETE", "severity": "high",
 "categories": ["insult"], "language": "en", "model_blind": false,
 "probabilities": {"Toxic": 0.9991, "Spam": 0.0009, "Normal": 0.0},
 "reasons": ["Personal insult directed at someone"],
 "evidence": [{"rule": "insult_directed_en", "text": "you are a worthless", "start": 0, "end": 19, "weight": 0.9},
              {"rule": "de_insult_strong", "text": "idiot", "start": 20, "end": 25, "weight": 0.78}],
 "top_tokens": [{"token": "idiot", "weight": 3.635}, {"token": "you", "weight": 0.682}]}
```

(Ответ сокращён.)

---

## 10. Веб-интерфейс

`make ui` → http://localhost:8501. Тема и порт: `.streamlit/config.toml`.

**Боковая панель:** порог 0.50–0.95 (шаг 0.05, по умолчанию 0.80); Strict mode = 0.55.

| Вкладка | Функции |
|---|---|
| Analyze | 16 примеров, поле контекста (строка = сообщение), карточка вердикта, категории и флаги, причины и guards, подсветка фрагментов, вероятности «итог» и «только модель», вклад токенов |
| Batch | строки или CSV (колонка `text`, иначе первая; до 5 000 строк), счётчики, таблица, выгрузка `moderation_report.csv` |
| Chat simulator | пользователи alice / bob / troll_99, логика бота (страйки), демо-сценарий, сброс |
| About | описание, категории, метрики из `reports/pipeline_evaluation.json`, добавление и удаление терминов словаря, ограничения |

---

## 11. Telegram-бот

### 11.1 Настройка

1. @BotFather → `/newbot` → скопировать токен.
2. `cp .env.example .env`, вписать `TELEGRAM_BOT_TOKEN`.
3. @BotFather → `/setprivacy` → бот → **Disable**, иначе бот не видит обычные сообщения группы.
4. `make bot` (long polling, публичный адрес и webhook не нужны).
5. Добавить в группу и назначить админом с правами **Delete messages** и **Ban/Restrict users**. Если privacy менялся после добавления — удалить и добавить заново.

Бот работает, пока запущен процесс. Смена токена: `/revoke` в BotFather → обновить `.env` → перезапуск.

### 11.2 Команды

| Команда | Доступ | Действие |
|---|---|---|
| `/start`, `/help` | все | описание, политика |
| `/status`, `/stats` | все | порог и счётчики |
| `/test <текст>` | все | проверка без удаления |
| `/set_threshold 0.50–0.99` | админы* | изменить τ |
| `/ban_word <фраза>` | админы* | добавить Toxic-термин (0.85) |
| `/allow_word <фраза>` | админы* | добавить в allow |
| `/reset_strikes <user_id>` или ответом на сообщение | админы* | обнулить страйки |

\* Порог, словарь и страйки **общие для всех чатов**. Если задан `ADMIN_USER_IDS`, менять их могут только эти пользователи (в любом чате). Если пуст — админы групп, в личном чате никто; при старте бот пишет предупреждение.

`/test` оценивается движком от имени технического пользователя `user_id=0`: увеличивает счётчики, а три одинаковых вызова за минуту дадут flood.

### 11.3 Обработка сообщения

1. Берётся текст или подпись; сообщения ботов игнорируются.
2. В группах админы и владелец пропускаются.
3. Анализ с контекстом: 3 последних сообщения этого пользователя (хранится до 5).
4. Flood: одно и то же 3+ раза за 60 с (и не Toxic) → Spam ≥ 0.95.
5. Действие:

| Ситуация | Действие бота |
|---|---|
| `self_harm_risk` и Normal | `ESCALATE`: без страйка; личное сообщение админам чата + ответ поддержки |
| Spam, conf ≥ τ | `SPAM_PURGE`: удалить, уведомить; без страйка |
| Toxic, conf ≥ τ_eff или critical | `WARN_DELETE`: удалить, уведомить, страйк |
| прочее | `ALLOW` |

`τ_eff = max(0.5, τ − 0.10·min(страйки, 2))`: при τ = 0.8 → 0.8 / 0.7 / 0.6.

| Страйк | Наказание |
|---|---|
| 1 | удаление и предупреждение |
| 2 | удаление и мут на 10 минут |
| 3+ | удаление и бан |

При ESCALATE бот отправляет каждому админу-человеку название чата, имя автора и текст (до 500 символов). Telegram доставит это только тем, кто нажал `/start` в личке с ботом. Фраза «A moderator has been notified» добавляется, только если доставлено хотя бы одно сообщение; иначе в лог пишется предупреждение.

### 11.4 Режимы и состояние

* Без `MODERATION_API_URL` — модель в процессе бота. С ним — `POST /moderate`, тайм-аут 1 с, при любой ошибке локальный расчёт (`fallbacks_used`).
* Страйки, статистика, история и порог — **в памяти**, общие для всех групп (ключ — `user_id`), теряются при перезапуске. Словарь сохраняется на диск.

### 11.5 Симуляция

`make simulate`: 10 сообщений от 4 пользователей. Ожидаемый итог: allowed 6, toxic 3 (страйки 1→3), spam 1.

---

## 12. Бенчмарки

### 12.1 Тест Jigsaw + SMS (N = 11 376)

| Система | Acc | Macro F1 | F1 N / T / S |
|---|---|---|---|
| Только модель | 0.9270 | **0.9227** | .949 / .871 / .949 |
| Гибрид | 0.9236 | 0.9088 | .946 / .871 / .910 |

| Precision / Recall | Normal | Toxic | Spam |
|---|---|---|---|
| Модель | .940 / .957 | .890 / .853 | .984 / .916 |
| Гибрид | .951 / .940 | .860 / .882 | .896 / .924 |

Матрицы ошибок (строки — истина, порядок N, T, S):

| | Модель: N | T | S | Гибрид: N | T | S |
|---|---|---|---|---|---|---|
| **N** | 7658 | 341 | 1 | 7523 | 466 | 11 |
| **T** | 477 | 2767 | 1 | 379 | 2863 | 3 |
| **S** | 9 | 2 | 120 | 9 | 1 | 121 |

Гибрид находит больше Toxic (+96) и Spam (+1), но даёт больше ложных срабатываний на Normal (+135). Тест состоит из английской Википедии и SMS и не содержит большинства категорий правил; ссылки и номера в комментариях снижают precision спама.

### 12.2 Наборы фраз

| Набор | Только модель | Гибрид | Характер |
|---|---|---|---|
| Stress, 80 (T 44, S 12, N 24) | 47.5 % | 100 % | **in-sample**: правила писались по нему; это регрессия, не оценка качества |
| Blind, 54 (T 24, S 10, N 20), первый прогон | 32 / 54 (59.3 %) | **50 / 54 (92.6 %)** | написан после настройки правил |
| Blind после 3 новых групп правил | — | 53 / 54 | уже регрессия |

Stress по классам (только модель): Normal 75 %, Toxic 43 %, Spam 8 %. Известный промах blind: обычная фраза с e-mail → Spam (по решению политики — REVIEW).

Оговорки: наборы маленькие и составлены авторами; правила подстраивались в том числе по ложным срабатываниям на тесте, а модель выбиралась по тесту без отдельной validation-выборки.

### 12.3 Скорость (ноутбук, CPU, `reports/deck_metrics.json`)

| Измерение | Значение |
|---|---|
| Одно сообщение, весь pipeline | ≈ 1 мс |
| Прогон теста пакетами по 500 | ≈ 1.9 мс/сообщение, ≈ 540 сообщений/с |
| Только классификатор | 0.7 µs/док |

Значения зависят от загрузки машины: повторные замеры давали 1–2 мс на сообщение и 340–540 сообщений/с. Тестовые комментарии длинные, поэтому пакетный прогон медленнее коротких реплик. Первый запрос может быть заметно медленнее.

---

## 13. Тесты

`make test` — 141 passed.

| Файл | Кол-во | Что проверяет |
|---|---|---|
| `test_adversarial.py` | 56 | угрозы, ненависть, обфускация, EN/RU, спам, отсутствие ложных срабатываний, эскалация, evidence, batch = single |
| `test_extended.py` | 39 | сарказм, dog-whistles, algospeak, UK/ES/DE/FR, язык, контекст, словарь, строгий порог |
| `test_defects.py` | 24 | guard на фрагменте, права на настройки, `/reset_strikes`, эскалация, токен не в логах |
| `test_api.py` | 11 | эндпоинты, валидация, latency |
| `test_telegram_bot.py` | 7 | allow, страйки, спам, порог, симуляция |
| `test_packaging.py` | 3 | обработчики бота, `/moderate`, файлы контейнеров |
| `test_blind_set.py` | 1 | 54 фразы blind-набора |

Живая связь с Telegram и Docker тестами не покрыты.

---

## 14. Docker

**Сборка и запуск в контейнерах не проверялись.**

```bash
cp .env.example .env
```

```bash
docker compose up -d --build
```

```bash
docker compose --profile bot up -d --build
```

| Сервис | Команда | Порт |
|---|---|---|
| `api` | uvicorn | 8000 |
| `ui` | streamlit | 8501 |
| `bot` (profile `bot`) | `telegram_bot.py`, `MODERATION_API_URL=http://api:8000/moderate` | — |

Один образ `python:3.12-slim` с `requirements-runtime.txt`; копируются `src`, `models`, `nltk_data`, два отчёта, `.streamlit`. `./data` монтируется в `/app/data` (общий словарь). `restart: unless-stopped`.

---

## 15. Безопасность и приватность

| Риск | Что сделать перед реальным использованием |
|---|---|
| URL Telegram API содержит токен | логгер `httpx` поднят до WARNING; не включать его ниже и не показывать старые логи |
| `ADMIN_USER_IDS` пуст | задать: иначе админ любой группы меняет настройки всех чатов |
| API без аутентификации и rate limit, CORS `*` | закрыть сетью или добавить ключ |
| Streamlit: CORS и XSRF-защита выключены | включить в `.streamlit/config.toml` |
| `joblib` = pickle, выполняет код при загрузке | загружать только свои модели |
| Сообщения и история нарушений хранятся в памяти | уведомить участников чата; на диск пишется только словарь |
| Токен в чате или репозитории | `/revoke` |

---

## 16. Известные дефекты и ограничения

### Открытые дефекты

| Важность | Дефект | Проявление |
|---|---|---|
| Средняя | Эллиптические оскорбления рядом с guard | «you are not stupid but worthless» → Normal |
| Средняя | Настройки и страйки общие для всех чатов | без `ADMIN_USER_IDS` админ любой группы влияет на все |
| Средняя | Бот не имеет очереди REVIEW | PII, неподдерживаемый язык и спорные случаи просто пропускаются |
| Средняя | `/allow_word idiot` не отменяет «you are a worthless idiot» | фрагмент другого правила не равен слову; модель не затрагивается |
| Низкая | Термин словаря с `ё` не срабатывает | текст приводится к `е`, термин — нет; добавлять через `е` |
| Низкая | HEALTHCHECK образа проверяет порт 8000 | `ui` и `bot` будут `unhealthy` |
| Низкая | `benchmark_deck.py` содержит первый blind-результат (50) константой | историческое значение, не пересчитывается |
| Низкая | Языковые правила пересекаются | `de_insult_strong` срабатывает на английское «idiot» и усиливает оценку |
| Низкая | `make deck` без `PPTX_SKILL_DIR` не применяет тему | пересборка заменит презентацию версией с другими цветами |
| Низкая | Мёртвый код | `_IPV4_RE` не используется (IP не детектируется), `mixed_cyr` не возвращается |

### Ограничения метода

* Сарказм — только по явным маркерам; ирония без маркеров не ловится.
* Контекст — 3 сообщения того же автора; ветка и адресат не учитываются.
* Правила есть для EN, RU, UK, ES, DE, FR; словари UK/ES/DE/FR компактные, носителями не проверялись. Казахский не покрыт.
* Латиница с кириллицей в пропорции `mixed` оценивается английской моделью.
* Новый сленг требует ручного добавления.
* Смещения данных: identity-термины и диалекты (Jigsaw), спам только из SMS.
* Изображения, голос, файлы не анализируются.
* Нужен человек для REVIEW и банов.

---

## 17. Решение проблем

| Симптом | Причина и решение |
|---|---|
| Бот отвечает на команды, но не видит сообщения | privacy включён: 11.1, шаг 3, затем перевести бота в группу заново |
| Бот не реагирует на ваши нарушения | вы админ; проверьте с обычного аккаунта |
| В логе `Failed to execute moderation action` | боту не хватает прав админа |
| `make bot` запускает симуляцию | пустой `TELEGRAM_BOT_TOKEN` |
| Telegram `Conflict` при polling | запущен второй экземпляр бота |
| `ModuleNotFoundError: nltk` | `pip install -r requirements-runtime.txt` |
| `Only bot admins can…` | ваш id не в `ADMIN_USER_IDS`; после изменения `.env` перезапустить бота |
| Админ не получил тревогу о self-harm | он должен нажать `/start` в личке с ботом |
| `Model artifacts missing` | нет файлов в `models/`: восстановить из git или 7.7 |
| Предупреждение версии при загрузке модели | поставить `scikit-learn==1.9.1` или переобучить |
| Порт занят | `.venv/bin/streamlit run src/app.py --server.port 8512` |
| Переобучение не меняет словарь | запустить `train_baseline.py` перед `model_comparison.py` |
| Ложное срабатывание | см. `evidence` и `guards` в `/moderate` или вкладке Analyze |

---

## 18. Расширение системы

**Правило** — в `extra_rules()` (`src/lexicons.py`):

```python
add("kz_insult", "insult", "Toxic", 0.8, r"\b(?:...)\b", "Причина", False)  # id, категория, класс, вес, regex, причина, severe
```

Добавьте тесты на срабатывание и на похожие безобидные фразы, затем `make test` и `make eval`.

**Язык:** правила → стоп-слова в `_STOP` или признаки письма в `detect_language` → `MODEL_UNTRUSTED_LANGS` и `SUPPORTED_LANGS` → названия в `app.py`.

**Категория:** добавить подпись в `CATEGORY_LABELS`.

**Модель:** добавить в `candidates` (`model_comparison.py`), изменить `winner_name`; нужен `predict_proba` и `classes_`. `top_tokens` требует линейную модель `lr` или `coef_`. Предобработка обучения и инференса должна совпадать.

**Направления развития:** многоязычный трансформер (XLM-R), guards на уровне фрагмента, контекст ветки, постоянное хранилище страйков, очередь модерации, переобучение по решениям модераторов, аудит смещений.

---

## 19. Структура репозитория

```
src/                  код (см. 1)
tests/                7 файлов, 141 тест
models/               векторизатор, модели, метаданные
data/raw, processed/  датасеты; custom_lexicon.json
nltk_data/            stopwords, wordnet, punkt
notebooks/            01 EDA · 02 preprocessing · 03 baseline · 04 evaluation ·
                      05 model exploration · 06 API · 07 UI · 08 bot (пустой)
reports/              метрики CSV/JSON, figures/
docs/                 презентация (16 слайдов), deck/ (генератор), img/
README.md             краткое описание
PLAN.md               план по неделям
Makefile · Dockerfile · docker-compose.yml · .env.example · requirements*.txt
.streamlit/           тема UI
```

Пересборка презентации: `npm install` в `docs/deck/`, затем `make deck`. Цифры берутся из `reports/deck_metrics.json` (часть значений в скрипте задана вручную); переменная `PPTX_SKILL_DIR` нужна для применения цветовой темы.

**Источники данных:** Jigsaw / Conversation AI (Kaggle), UCI SMS Spam Collection. Учебный проект.
