PY ?= .venv/bin/python

.PHONY: install test api ui bot simulate eval deck docker-up docker-bot

install:            ## create venv and install everything
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-runtime.txt pytest

test:               ## 141 tests: API, bot, adversarial, extended languages, regressions
	$(PY) -m pytest -q

api:                ## REST API on :8000 (docs at /docs)
	$(PY) -m uvicorn src.api:app --port 8000

ui:                 ## web UI on :8501
	.venv/bin/streamlit run src/app.py

bot:                ## live Telegram bot (needs TELEGRAM_BOT_TOKEN in .env)
	$(PY) src/telegram_bot.py

simulate:           ## offline bot scenario, no token needed
	$(PY) src/telegram_bot.py --simulate

eval:               ## model-only vs hybrid on the held-out test set
	$(PY) src/evaluate_pipeline.py

deck:               ## rebuild docs/Moderation_Studio.pptx (needs: npm i pptxgenjs in docs/deck)
	cd docs/deck && node build_deck.js

docker-up:          ## API + UI in containers
	docker compose up -d --build

docker-bot:         ## API + UI + Telegram bot in containers
	docker compose --profile bot up -d --build
