"""Regression tests: guard bypass, bot permissions, /reset_strikes, self-harm escalation, token leaking into logs."""
import asyncio
import logging
import os
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.moderation import get_pipeline
from src.telegram_bot import create_telegram_bot_application

TOKEN = "123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11"
OWNER, STRANGER, TROLL = 1, 2, 3


@pytest.mark.parametrize("text", [
    "you are not stupid, you are a worthless idiot",
    "you are not stupid you are an idiot",
    "great job, you worthless idiot",
    "this is the shit, you pathetic loser",
    "you're a genius, now shut up you moron",
    "don't call people idiots, you moron",
    "ты не дурак, ты конченый дебил",
    "I want to kill myself, and you are a worthless idiot",
])
def test_guard_covers_only_its_own_fragment(text):
    assert get_pipeline().analyze(text).label == "Toxic"


@pytest.mark.parametrize("text", [
    "you are not stupid", "don't call people idiots", "This movie was the shit", "I hate this bug so much",
    "great job, thanks for the help", "Don't be so hard on yourself, you're not stupid", "ты не дурак, не переживай",
])
def test_guards_still_protect_harmless_messages(text):
    assert get_pipeline().analyze(text).label == "Normal"


def _bot(monkeypatch, owners):
    monkeypatch.setenv("ADMIN_USER_IDS", owners)
    monkeypatch.delenv("MODERATION_API_URL", raising=False)
    app, engine = create_telegram_bot_application(TOKEN)
    handlers = {}
    for group in app.handlers.values():
        for h in group:
            for name in getattr(h, "commands", []):
                handlers[name] = h.callback
            if not hasattr(h, "commands"):
                handlers["message"] = h.callback
    return handlers, engine


def _update(user_id, chat_type="supergroup", text="", reply_to=None):
    message = SimpleNamespace(text=text, caption=None, reply_text=AsyncMock(), delete=AsyncMock(),
                              reply_to_message=reply_to)
    user = SimpleNamespace(id=user_id, username=f"user{user_id}", first_name="u", is_bot=False)
    return SimpleNamespace(message=message, effective_message=message, effective_user=user,
                           effective_chat=SimpleNamespace(id=-100, type=chat_type, title="Test chat"))


def _context(status="member", args=(), admins=()):
    bot = SimpleNamespace(get_chat_member=AsyncMock(return_value=SimpleNamespace(status=status)),
                          get_chat_administrators=AsyncMock(return_value=list(admins)),
                          send_message=AsyncMock())
    return SimpleNamespace(args=list(args), bot=bot)


@pytest.mark.parametrize("owners,user,chat_type,status,allowed", [
    ("", STRANGER, "private", "member", False),            # a stranger in a private chat is never an admin
    ("", STRANGER, "supergroup", "member", False),
    ("", STRANGER, "supergroup", "administrator", True),   # fallback when no owner is configured
    (str(OWNER), OWNER, "private", "member", True),
    (str(OWNER), STRANGER, "supergroup", "creator", False),  # admin of some other group
])
def test_who_can_change_global_settings(monkeypatch, owners, user, chat_type, status, allowed):
    handlers, engine = _bot(monkeypatch, owners)
    asyncio.run(handlers["set_threshold"](_update(user, chat_type), _context(status, ["0.6"])))
    assert (engine.threshold == 0.6) is allowed


def test_reset_strikes_by_id_and_by_reply(monkeypatch):
    handlers, engine = _bot(monkeypatch, str(OWNER))
    for reply_mode in (False, True):
        asyncio.run(engine.evaluate_message("you are a worthless idiot", user_id=TROLL))
        assert engine.strike_records[TROLL].strikes == 1
        reply = SimpleNamespace(from_user=SimpleNamespace(id=TROLL)) if reply_mode else None
        asyncio.run(handlers["reset_strikes"](_update(OWNER, reply_to=reply),
                                              _context(args=[] if reply_mode else [str(TROLL)])))
        assert engine.strike_records[TROLL].strikes == 0


@pytest.mark.parametrize("delivery_works", [True, False])
def test_escalation_claims_notification_only_when_sent(monkeypatch, delivery_works):
    handlers, _ = _bot(monkeypatch, str(OWNER))
    admin = SimpleNamespace(user=SimpleNamespace(id=OWNER, is_bot=False))
    ctx = _context(admins=[admin])
    if not delivery_works:
        ctx.bot.send_message.side_effect = RuntimeError("bot was not started by the admin")
    update = _update(STRANGER, text="I want to kill myself")
    asyncio.run(handlers["message"](update, ctx))
    ctx.bot.send_message.assert_awaited_once()
    assert ctx.bot.send_message.await_args.kwargs["chat_id"] == OWNER
    reply = update.message.reply_text.await_args.args[0]
    assert ("moderator has been notified" in reply) is delivery_works
    update.message.delete.assert_not_awaited()


def test_http_client_does_not_log_the_token():
    assert not logging.getLogger("httpx").isEnabledFor(logging.INFO)
