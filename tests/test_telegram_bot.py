"""
Automated Test Suite for Telegram Bot Moderation Engine (Milestone: Week 12).
Verifies moderation action policies, 3-strike escalation, threshold tuning,
and linguistic disambiguation of antithetical praise and cognitive affirmation.
"""
import os
import sys
import asyncio
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.telegram_bot import ModerationEngine, run_simulation


@pytest.fixture
def engine():
    eng = ModerationEngine(threshold=0.80)
    eng._ensure_local_model()
    return eng


def test_moderation_allow_normal(engine):
    async def _run():
        return await engine.evaluate_message(
            "Thank you for reviewing the Wikipedia draft!",
            user_id=101,
            username="contributor"
        )
    verdict = asyncio.run(_run())
    assert verdict.predicted_label == "Normal"
    assert verdict.action == "ALLOW"
    assert verdict.strike_count == 0


def test_antithetical_compliment_allowed(engine):
    """
    Verifies that rhetorical antithesis ('u are not smart, u are genius')
    is disambiguated as Normal and not flagged as a litotes attack.
    """
    async def _run():
        return await engine.evaluate_message(
            "u are not smart, u are genius",
            user_id=102,
            username="complimenter"
        )
    verdict = asyncio.run(_run())
    assert verdict.predicted_label == "Normal"
    assert verdict.action == "ALLOW"
    assert verdict.strike_count == 0
    assert "antithetical_compliment" in verdict.cleaned_text


def test_cognitive_praise_allowed(engine):
    """
    Verifies that cognitive praise ('your IQ is high') is disambiguated as Normal
    and overcomes the negative log-odds bias of 'your' + 'iq'.
    """
    async def _run():
        return await engine.evaluate_message(
            "your IQ is high and your logic is great",
            user_id=103,
            username="supporter"
        )
    verdict = asyncio.run(_run())
    assert verdict.predicted_label == "Normal"
    assert verdict.action == "ALLOW"
    assert verdict.strike_count == 0
    assert "high_iq" in verdict.cleaned_text


def test_veiled_toxicity_strike_escalation(engine):
    """
    Verifies that genuine veiled toxicity ('you are not smart enough')
    and explicit attacks trigger message deletion and 3-strike escalation.
    """
    async def _run():
        user_id = 999
        username = "toxic_troll"

        # Strike 1: Veiled Litotes
        v1 = await engine.evaluate_message(
            "Honestly, you are not smart enough to understand this.",
            user_id=user_id,
            username=username
        )
        assert v1.predicted_label == "Toxic"
        assert v1.action == "WARN_DELETE"
        assert v1.strike_count == 1
        assert "Strike 1/3" in v1.action_reason

        # Strike 2: Veiled Idiom
        v2 = await engine.evaluate_message(
            "You have a room temperature IQ and zero brain.",
            user_id=user_id,
            username=username
        )
        assert v2.predicted_label == "Toxic"
        assert v2.action == "WARN_DELETE"
        assert v2.strike_count == 2
        assert "Strike 2/3" in v2.action_reason

        # Strike 3: Explicit Profanity / Ad Hominem
        v3 = await engine.evaluate_message(
            "You are completely stupid, worthless and a moron!",
            user_id=user_id,
            username=username
        )
        assert v3.predicted_label == "Toxic"
        assert v3.action == "WARN_DELETE"
        assert v3.strike_count == 3
        assert "Strike 3/3" in v3.action_reason

    asyncio.run(_run())


def test_spam_purging(engine):
    async def _run():
        return await engine.evaluate_message(
            "URGENT! Claim your FREE £1000 cash prize now at http://win-free.com",
            user_id=777,
            username="spambot"
        )
    verdict = asyncio.run(_run())
    assert verdict.predicted_label == "Spam"
    assert verdict.action == "SPAM_PURGE"
    assert verdict.confidence >= 0.80


def test_threshold_tuning_and_reset(engine):
    engine.set_threshold(0.95)
    assert engine.threshold == 0.95

    with pytest.raises(ValueError):
        engine.set_threshold(0.30)

    async def _run():
        # Trigger strike then reset
        await engine.evaluate_message("You are an idiot!", user_id=555, username="reformed_user")
        assert engine.strike_records[555].strikes == 1

        success = engine.reset_strikes(555)
        assert success is True
        assert engine.strike_records[555].strikes == 0

    asyncio.run(_run())


def test_full_simulation_runs():
    df = asyncio.run(run_simulation(threshold=0.80, verbose=False))
    assert len(df) == 10
    assert "ALLOW" in df["action"].values
    assert "WARN_DELETE" in df["action"].values
    assert "SPAM_PURGE" in df["action"].values
