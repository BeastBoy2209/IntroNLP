"""Packaging smoke tests: bot wiring, API /moderate, container files."""
import os
import sys

from fastapi.testclient import TestClient

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.api import app
from src.telegram_bot import create_telegram_bot_application


def test_bot_application_builds_with_all_handlers():
    application, engine = create_telegram_bot_application("123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11")
    cmds = {c for group in application.handlers.values() for h in group for c in getattr(h, "commands", [])}
    assert {"start", "help", "status", "test", "set_threshold", "ban_word", "allow_word"} <= cmds


def test_moderate_endpoint_full_verdict():
    with TestClient(app) as c:
        r = c.post("/moderate", json={"text": "ты тупой урод", "context": []})
        assert r.status_code == 200
        d = r.json()
        assert d["label"] == "Toxic" and d["action"] == "DELETE" and d["evidence"] and d["language"] == "ru"
        r = c.post("/moderate", json={"text": "back", "context": ["watch your"]})
        assert r.json()["label"] == "Toxic"


def test_container_files_present():
    for f in ("Dockerfile", "docker-compose.yml", ".env.example", "requirements-runtime.txt", "Makefile"):
        assert os.path.exists(os.path.join(ROOT, f)), f
