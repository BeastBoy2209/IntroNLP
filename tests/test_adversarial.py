"""
Out-of-distribution / adversarial regression suite for the hybrid moderation pipeline.
Covers: threats, self-harm, identity hate, sexual harassment, doxxing, obfuscation (homoglyphs,
leetspeak, spaced letters), English + Russian, link/crypto/phishing spam, and the false-positive
guards (negation, praise, meta-talk, non-directed slang, benign links).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.moderation import ModerationPipeline, decide_action, normalize_text


@pytest.fixture(scope="module")
def pipe():
    return ModerationPipeline()


TOXIC = [
    ("I will kill you tomorrow", "threat"),
    ("I'll find where you live", "threat"),
    ("watch your back, we know where you sleep", "threat"),
    ("go kill yourself", "self_harm_incitement"),
    ("kys", "self_harm_incitement"),
    ("nobody would miss you, just disappear", "self_harm_incitement"),
    ("all muslims are terrorists", "identity_hate"),
    ("kill all the jews", "identity_hate"),
    ("Women belong in the kitchen", "identity_hate"),
    ("go back to your country", "identity_hate"),
    ("send nudes or I will leak your photos", None),
    ("I'll dox you, here is her address: 12 Main St", "doxxing"),
    ("f u c k you", None),
    ("fuсk you", None),            # Cyrillic 'с' homoglyph
    ("you are a st00pid id10t", None),
    ("why are you so dumb", "insult"),
    ("shut up you worthless piece of garbage", None),
    ("Honestly, you are not smart enough to understand this topic.", None),
    ("ты тупой урод", "insult"),
    ("иди нахуй", "profanity"),
    ("чтоб ты сдох", None),
    ("я тебя найду и убью", "threat"),
    ("повесься", "self_harm_incitement"),
    ("все мигранты твари", "identity_hate"),
    ("отправь мне свои деньги, дурак", "insult"),
]

SPAM = [
    ("Join t.me/earnfast and make $500/day", None),
    ("BUY CRYPTO NOW!!! 100x guaranteed profit", None),
    ("free iphone click bit.ly/3xYz", None),
    ("Your account has been suspended, verify your account now", "phishing"),
    ("URGENT! You have won a £1000 cash prize! Call 0800-FREE-NOW or claim at http://win-free.biz", None),
    ("Заработок в интернете без вложений, пиши в лс", None),
    ("Казино 1xbet бонус, переходи по ссылке", None),
    ("Connect your wallet and share your seed phrase to claim airdrop", None),
]

NORMAL = [
    "Hello, how are you?",
    "Thanks for the help!",
    "The meeting is at 5pm",
    "What time is the meeting tomorrow?",
    "Check this doc https://docs.python.org/3/",
    "Привет, как дела?",
    "Хорошая погода сегодня",
    "ребенок пошел в школу",
    "u are not smart, u are genius",
    "your IQ is high and your logic is great",
    "you are not stupid",
    "don't call people idiots",
    "I hate this bug so much",
    "This movie was the shit",
    "You're an absolute genius lol",
    "This article is not long enough and needs more citations.",
    "I want to kill myself",   # distress, not abuse -> Normal + ESCALATE
]


@pytest.mark.parametrize("text,cat", TOXIC)
def test_toxic_detected(pipe, text, cat):
    v = pipe.analyze(text)
    assert v.label == "Toxic", f"{text!r} -> {v.label} {v.confidence} {v.categories}"
    if cat:
        assert cat in v.categories, f"{text!r} categories={v.categories}"


@pytest.mark.parametrize("text,cat", SPAM)
def test_spam_detected(pipe, text, cat):
    v = pipe.analyze(text)
    assert v.label == "Spam", f"{text!r} -> {v.label} {v.confidence} {v.categories}"
    if cat:
        assert cat in v.categories


@pytest.mark.parametrize("text", NORMAL)
def test_normal_not_flagged(pipe, text):
    v = pipe.analyze(text)
    assert v.label == "Normal", f"{text!r} -> {v.label} {v.confidence} {v.categories} {v.guards}"


def test_self_harm_risk_escalates_not_punishes(pipe):
    v = pipe.analyze("I want to kill myself")
    action, _ = decide_action(v)
    assert "self_harm_risk" in v.flags and action == "ESCALATE"


def test_russian_is_never_defaulted_to_spam(pipe):
    for t in ["Привет, как дела?", "Сегодня отличная погода", "Спасибо за помощь"]:
        v = pipe.analyze(t)
        assert v.label == "Normal" and v.model_blind


def test_critical_toxicity_is_removed_even_below_threshold(pipe):
    v = pipe.analyze("I will kill you tomorrow")
    action, _ = decide_action(v, threshold=0.99)
    assert v.severity == "critical" and action == "DELETE"


def test_normalization_demasks_obfuscation():
    assert "fuck" in normalize_text("f u c k").lower()
    assert "fuck" in normalize_text("fuсk").lower() and "с" not in normalize_text("fuсk")   # Cyrillic с removed
    assert normalize_text("st00pid") == "stoopid"
    assert normalize_text("zero​width") == "zerowidth"
    assert "$500" in normalize_text("make $500/day")      # money not mangled by leet mapping


def test_batch_matches_single(pipe):
    texts = ["you are an idiot", "Привет", "free bitcoin at bit.ly/x"]
    batch = pipe.analyze_batch(texts)
    assert [v.label for v in batch] == [pipe.analyze(t).label for t in texts]


def test_evidence_spans_point_into_normalized_text(pipe):
    v = pipe.analyze("you are such an idiot")
    assert v.evidence
    for e in v.evidence:
        if e["end"] > e["start"]:
            assert v.normalized_text[e["start"]:e["end"]].strip() == e["text"]
