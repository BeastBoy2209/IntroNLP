# One image, three entry points: API (default), Streamlit UI, Telegram bot.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements-runtime.txt .
RUN pip install -r requirements-runtime.txt

COPY src ./src
COPY models ./models
COPY nltk_data ./nltk_data
COPY reports/pipeline_evaluation.json reports/model_comparison.csv ./reports/
COPY .streamlit ./.streamlit
RUN mkdir -p data

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)" || exit 1

# default: REST API.  Override the command for the UI or the bot (see docker-compose.yml)
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
