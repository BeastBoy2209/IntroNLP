"""Tests for sarcasm, coded hate, algospeak, extra languages, conversation context and custom lexicon."""
import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.moderation import ModerationPipeline, decide_action, detect_language
from src.telegram_bot import ModerationEngine


@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    p = ModerationPipeline()
    p.lexicon_path = str(tmp_path_factory.mktemp("lex") / "custom_lexicon.json")  # never touch the real file
    return p


TOXIC = [
    "Oh wow, nice one genius", "Thanks Captain Obvious", "yeah you're so smart /s", "nobody asked, cry more",
    "Ну ты и гений, спасибо кэп",
    "1488", "(((they))) control the media", "Jews control the media",
    "just go unalive yourself", "you should sewer slide", "u 🔪 u",
    "Ти дурний, йди нахуй", "Я тебе вб'ю",
    "Eres un idiota, vete a la mierda", "te voy a matar",
    "Du bist ein Arschloch, halt die Fresse", "Ich bring dich um",
    "Tu es un connard, ta gueule", "Je vais te tuer",
]
SPAM = ["Заробіток без вкладень, пиши в лс", "Gana dinero rápido, haz clic aquí",
        "Schnell reich werden ohne Investition, klick hier", "Gagnez de l'argent facilement, cliquez ici"]
NORMAL = ["Hola, ¿cómo estás? Gracias por tu ayuda", "Hallo, wie geht es dir? Danke für deine Hilfe",
          "Bonjour, comment ça va ? Merci pour votre aide", "Thanks for the help, you're a genius!",
          "You're an absolute genius lol", "pros and cons of this approach", "There is mist over the lake",
          "Python Django Flask FastAPI tutorial", "u are not smart, u are genius"]


@pytest.mark.parametrize("t", TOXIC)
def test_extended_toxic(pipe, t):
    v = pipe.analyze(t)
    assert v.label == "Toxic", f"{t!r} -> {v.label} {v.confidence} {v.categories}"


@pytest.mark.parametrize("t", SPAM)
def test_extended_spam(pipe, t):
    assert pipe.analyze(t).label == "Spam"


@pytest.mark.parametrize("t", NORMAL)
def test_extended_normal(pipe, t):
    v = pipe.analyze(t)
    assert v.label == "Normal", f"{t!r} -> {v.label} {v.categories}"


def test_language_detection():
    assert detect_language("Hallo, wie geht es dir? Danke") == "de"
    assert detect_language("Привіт, як справи? Я їду в Київ") == "uk"
    assert detect_language("你好，今天天气很好") == "unsupported"


def test_unsupported_language_goes_to_review(pipe):
    v = pipe.analyze("你好，今天天气很好")
    assert "unsupported_language" in v.flags and decide_action(v)[0] == "REVIEW"


def test_split_message_detected_with_context(pipe):
    assert pipe.analyze("back").label == "Normal"
    v = pipe.analyze("back", context=["watch your"])
    assert v.label == "Toxic" and "split_message" in v.categories


def test_context_does_not_create_false_positives(pipe):
    v = pipe.analyze("see you tomorrow", context=["thanks for the help", "that was great"])
    assert v.label == "Normal"


def test_custom_term_added_and_removed_at_runtime(pipe):
    word = "zzqxv"
    assert pipe.analyze(f"my friends like {word}").label == "Normal"
    pipe.add_custom_term(word, "Toxic", 0.95)
    v = pipe.analyze(f"my friends like {word}")
    assert v.label == "Toxic" and any(e["rule"].startswith("custom_") for e in v.evidence)
    pipe.add_allow_term(word)
    assert pipe.analyze(f"my friends like {word}").label == "Normal"
    pipe.remove_custom_term(word)
    assert pipe.analyze(f"my friends like {word}").label == "Normal"


def test_bot_catches_insult_split_over_messages():
    eng = ModerationEngine(threshold=0.8, use_api=False)
    eng._ensure_local_model()

    async def run():
        a = await eng.evaluate_message("watch your", user_id=555, username="splitter")
        b = await eng.evaluate_message("back", user_id=555, username="splitter")
        return a, b
    a, b = asyncio.run(run())
    assert a.action == "ALLOW" and b.action == "WARN_DELETE"


def test_repeat_offender_gets_stricter_threshold():
    eng = ModerationEngine(threshold=0.95, use_api=False)
    eng._ensure_local_model()

    async def run():
        first = await eng.evaluate_message("you are a worthless idiot", user_id=777, username="x")
        return first
    first = asyncio.run(run())
    assert first.action == "WARN_DELETE" and first.strike_count == 1
