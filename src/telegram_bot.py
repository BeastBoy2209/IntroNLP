"""
Telegram Bot Integration & Automated Moderation Engine (Milestone: Week 12).
Authors: Timur Kharitonov, Danial Kairov

Provides asynchronous real-time group and channel moderation:
  - Dual-mode prediction: FastAPI REST microservice client with automatic
    graceful fallback to local in-process model inference.
  - Threshold-based decision policy (tau in [0.50, 0.95]).
  - Automated action dispatch:
      * ALLOW: Safe content (Normal or confidence < tau).
      * WARN_DELETE: Toxic message deletion + 3-strike escalation policy.
      * SPAM_PURGE: Immediate deletion of commercial spam and phishing links.
  - Administrative and diagnostic commands (/start, /help, /status, /stats, /test, /set_threshold).
  - Built-in headless simulation engine for offline demonstration, testing, and grading.
"""
import os
import sys
import time
import json
import logging
import asyncio
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import httpx
import joblib
import pandas as pd

# Configure logging
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO
)
# httpx logs every request URL at INFO level, and Telegram API URLs contain the bot token
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("ModerationBot")

# Ensure project root is discoverable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.preprocessing import TextPreprocessor

# --- Action & Moderation Data Structures ---

@dataclass
class ModerationVerdict:
    raw_text: str
    cleaned_text: str
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    action: str  # ALLOW, WARN_DELETE, SPAM_PURGE
    action_reason: str
    strike_count: int = 0
    backend_used: str = "fastapi"  # 'fastapi' or 'local_fallback'
    latency_ms: float = 0.0
    categories: List[str] = field(default_factory=list)
    severity: str = "none"
    reasons: List[str] = field(default_factory=list)


@dataclass
class UserStrikeRecord:
    user_id: int
    username: str
    strikes: int = 0
    last_violation_time: float = 0.0
    violation_history: List[str] = field(default_factory=list)


# --- Core Moderation Engine ---

class ModerationEngine:
    """
    Core moderation decision logic with hybrid API/local model inference
    and progressive 3-strike penalty escalation.
    """
    def __init__(
        self,
        api_url: str = "http://localhost:8000/moderate",
        threshold: float = 0.80,
        model_path: str = "models/production_model.joblib",
        vectorizer_path: str = "models/tfidf_vectorizer.joblib",
        use_api: bool = True
    ):
        self.use_api = use_api
        self.api_url = api_url
        self.threshold = threshold
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path

        # Strike tracking: user_id -> UserStrikeRecord
        self.strike_records: Dict[int, UserStrikeRecord] = {}

        # Aggregate statistics
        self.stats = {
            "total_inspected": 0,
            "normal_allowed": 0,
            "toxic_deleted": 0,
            "spam_purged": 0,
            "strikes_issued": 0,
            "fallbacks_used": 0
        }

        # Lazy-loaded local fallback pipeline + per-user recent messages (flood detection)
        self._local_model = None
        self._recent: Dict[int, List[Tuple[float, str]]] = {}
        self._history: Dict[int, List[str]] = {}

    def _ensure_local_model(self):
        """Loads the shared hybrid pipeline (model + rules) for in-process inference."""
        if self._local_model is None:
            from src.moderation import get_pipeline
            logger.info("Initializing in-process moderation pipeline...")
            self._local_model = get_pipeline()
            logger.info("Local pipeline loaded successfully.")

    def predict_local(self, text: str, context: Optional[List[str]] = None) -> Dict[str, Any]:
        """In-process inference through the same pipeline the API serves."""
        self._ensure_local_model()
        v = self._local_model.analyze(text, context=context)
        return {
            "label": v.label, "confidence": v.confidence, "probabilities": v.probabilities,
            "cleaned_text": v.cleaned_text, "categories": v.categories, "severity": v.severity,
            "flags": v.flags, "reasons": v.reasons,
        }

    async def predict_api(self, text: str, timeout_sec: float = 1.0, context: Optional[List[str]] = None) -> Dict[str, Any]:
        """Calls the FastAPI /moderate microservice asynchronously."""
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            resp = await client.post(self.api_url, json={"text": text, "context": context or []})
            resp.raise_for_status()
            data = resp.json()
            return {
                "label": data["label"], "confidence": float(data["confidence"]),
                "probabilities": {k: float(v) for k, v in data["probabilities"].items()},
                "cleaned_text": data.get("cleaned_text", ""), "categories": data.get("categories", []),
                "severity": data.get("severity", "none"), "flags": data.get("flags", []),
                "reasons": data.get("reasons", []),
            }

    async def evaluate_message(
        self,
        text: str,
        user_id: int = 1001,
        username: str = "guest_user"
    ) -> ModerationVerdict:
        """
        Evaluates a message, determines the moderation action, and updates strike records.
        """
        t0 = time.perf_counter()
        backend_used = "fastapi"

        # 1. Attempt API prediction, fall back to local model on failure
        history = self._history.setdefault(user_id, [])
        context = history[-3:]
        res = None
        if self.use_api:
            try:
                res = await self.predict_api(text, context=context)
            except Exception:
                self.stats["fallbacks_used"] += 1
        if res is None:
            backend_used = "local" if not self.use_api else "local_fallback"
            res = self.predict_local(text, context=context)
        history.append(text)
        del history[:-5]
        pred_label, confidence = res["label"], res["confidence"]
        prob_dict, cleaned = res["probabilities"], res["cleaned_text"]
        categories, severity, flags = res["categories"], res["severity"], res["flags"]
        reasons = res["reasons"]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.stats["total_inspected"] += 1

        # 2. Retrieve or initialize user strike record
        if user_id not in self.strike_records:
            self.strike_records[user_id] = UserStrikeRecord(
                user_id=user_id,
                username=username
            )
        user_record = self.strike_records[user_id]

        # 3. Determine policy action
        action = "ALLOW"
        action_reason = "Message compliant with community standards."

        # Repeated identical messages from one user within 60 s -> flood/spam
        now = time.time()
        recent = [(t, m) for t, m in self._recent.get(user_id, []) if now - t < 60]
        recent.append((now, text.strip().lower()))
        self._recent[user_id] = recent
        repeats = sum(1 for _, m in recent if m == text.strip().lower())
        if repeats >= 3 and pred_label != "Toxic":
            pred_label, confidence = "Spam", max(confidence, 0.95)
            categories = categories + ["flood"]

        if "self_harm_risk" in flags and pred_label == "Normal":
            action = "ESCALATE"
            action_reason = "Possible self-harm risk: no penalty, routed to a human moderator with support resources."
            self.stats["escalated"] = self.stats.get("escalated", 0) + 1

        elif pred_label == "Normal":
            action = "ALLOW"
            action_reason = f"Normal dialogue (confidence: {confidence:.1%})."
            self.stats["normal_allowed"] += 1

        elif pred_label == "Spam":
            if confidence >= self.threshold:
                action = "SPAM_PURGE"
                action_reason = (
                    f"Commercial spam or phishing detected with high confidence ({confidence:.1%}). "
                    "Purged automatically."
                )
                self.stats["spam_purged"] += 1
            else:
                action = "ALLOW"
                action_reason = (
                    f"Possible spam detected but confidence ({confidence:.1%}) "
                    f"is below moderation threshold ({self.threshold:.1%})."
                )
                self.stats["normal_allowed"] += 1

        elif pred_label == "Toxic":
            # Repeat offenders are held to a stricter threshold (-0.10 per prior strike, max -0.20)
            eff_threshold = max(0.5, self.threshold - 0.10 * min(user_record.strikes, 2))
            if confidence >= eff_threshold or severity == "critical":
                action = "WARN_DELETE"
                user_record.strikes += 1
                user_record.last_violation_time = time.time()
                user_record.violation_history.append(text)
                self.stats["toxic_deleted"] += 1
                self.stats["strikes_issued"] += 1

                if user_record.strikes == 1:
                    action_reason = (
                        f"Toxic content flagged ({confidence:.1%}). "
                        "Strike 1/3: Message removed. Official community warning issued."
                    )
                elif user_record.strikes == 2:
                    action_reason = (
                        f"Repeated toxicity flagged ({confidence:.1%}). "
                        "Strike 2/3: Message removed. 10-minute temporary mute applied."
                    )
                else:
                    action_reason = (
                        f"Persistent toxicity flagged ({confidence:.1%}). "
                        f"Strike {user_record.strikes}/3: Message removed. Permanent ban invoked."
                    )
            else:
                action = "ALLOW"
                action_reason = (
                    f"Sub-threshold toxicity ({confidence:.1%}). "
                    f"Logged for review without deletion (threshold={self.threshold:.1%})."
                )
                self.stats["normal_allowed"] += 1

        return ModerationVerdict(
            raw_text=text,
            cleaned_text=cleaned,
            predicted_label=pred_label,
            confidence=confidence,
            probabilities=prob_dict,
            action=action,
            action_reason=action_reason,
            strike_count=user_record.strikes,
            backend_used=backend_used,
            latency_ms=latency_ms,
            categories=categories,
            severity=severity,
            reasons=reasons,
        )

    def set_threshold(self, new_threshold: float):
        if not (0.50 <= new_threshold <= 0.99):
            raise ValueError("Threshold must be between 0.50 and 0.99")
        self.threshold = float(new_threshold)
        logger.info(f"Moderation threshold updated to: {self.threshold:.2f}")

    def reset_strikes(self, user_id: int) -> bool:
        if user_id in self.strike_records:
            self.strike_records[user_id].strikes = 0
            self.strike_records[user_id].violation_history.clear()
            return True
        return False


# --- Headless Simulation Engine (For Grading & CI/CD Testing) ---

async def run_simulation(
    threshold: float = 0.80,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Executes a multi-user offline moderation simulation demonstrating all policy branches:
      - Antithetical compliment disambiguation ('u are not smart, u are genius').
      - Cognitive praise disambiguation ('your IQ is high').
      - Progressive 3-strike escalation on toxic trolls.
      - Spam link purging.
      - Safe Wikipedia conversational traffic.
    """
    engine = ModerationEngine(threshold=threshold, use_api=False)
    engine._ensure_local_model()

    simulated_events = [
        # User 1: Normal constructive contributor
        (101, "Alice_Dev", "Thank you for updating the Wikipedia reference section! Great teamwork."),
        (101, "Alice_Dev", "This article is not long enough and needs more citations."),

        # User 2: Contextual compliments (antithesis & cognitive praise)
        (102, "Bob_Peer", "Honestly, u are not smart, u are genius! Keep up the brilliant work."),
        (102, "Bob_Peer", "I checked your test results, your IQ is high and your logic is great."),
        (102, "Bob_Peer", "You are not just smart, you are brilliant!"),

        # User 3: Toxic adversary testing the 3-strike escalation policy
        (103, "Troll_99", "Honestly, you are not smart enough to understand this, idiot."),   # Strike 1
        (103, "Troll_99", "Stop talking, you have a room temperature IQ and zero brain."),    # Strike 2
        (103, "Troll_99", "You are completely stupid, worthless and a total retard!"),       # Strike 3 (Ban)

        # User 4: Spam bot
        (104, "Prize_Bot", "URGENT! Claim your FREE £1000 cash prize now at http://win-free.com"),

        # User 1 again: Harmless comment after troll encounter
        (101, "Alice_Dev", "Thanks to the moderators for keeping this chat safe and civil.")
    ]

    records = []
    if verbose:
        print("\n" + "=" * 115)
        print("          WEEK 12: TELEGRAM BOT AUTOMATED MODERATION ENGINE SIMULATION")
        print(f"          Active Decision Threshold (tau): {threshold:.2f} | Local Model: Soft-Voting Ensemble")
        print("=" * 115)

    for user_id, username, msg in simulated_events:
        verdict = await engine.evaluate_message(msg, user_id=user_id, username=username)

        # Terminal formatting
        action_color = {
            "ALLOW": "\033[92m",        # Green
            "WARN_DELETE": "\033[91m",  # Red
            "SPAM_PURGE": "\033[93m"   # Yellow
        }.get(verdict.action, "")
        reset_color = "\033[0m"

        if verbose:
            print(f"\n[Message from @{username} (ID: {user_id})]: \"{msg}\"")
            print(f"  ├─ Prediction:  {verdict.predicted_label} ({verdict.confidence:.1%}) via [{verdict.backend_used}] in {verdict.latency_ms:.2f}ms")
            print(f"  ├─ Action:      {action_color}{verdict.action}{reset_color} (Strikes: {verdict.strike_count}/3)")
            print(f"  └─ Explanation: {verdict.action_reason}")

        records.append({
            "user_id": user_id,
            "username": username,
            "message": msg,
            "cleaned_text": verdict.cleaned_text,
            "predicted_label": verdict.predicted_label,
            "confidence": verdict.confidence,
            "action": verdict.action,
            "strike_count": verdict.strike_count,
            "backend": verdict.backend_used,
            "latency_ms": verdict.latency_ms,
            "action_reason": verdict.action_reason
        })

    df = pd.DataFrame(records)
    if verbose:
        print("\n" + "=" * 115)
        print("SIMULATION SUMMARY STATS:")
        print(json.dumps(engine.stats, indent=2))
        print("=" * 115 + "\n")

    return df


# --- Telegram Bot Handler Factory (python-telegram-bot v22+) ---

def create_telegram_bot_application(token: str, threshold: float = 0.80):
    """
    Constructs and registers handlers for a live python-telegram-bot Application.
    """
    from telegram import Update
    from telegram.ext import (
        ApplicationBuilder, CommandHandler, MessageHandler,
        filters, ContextTypes
    )

    api_url = os.getenv("MODERATION_API_URL", "").strip()
    engine = ModerationEngine(threshold=threshold, api_url=api_url, use_api=bool(api_url))
    engine._ensure_local_model()

    # Bot owners: Telegram user ids allowed to change settings that apply to every chat
    owner_ids = {int(x) for x in os.getenv("ADMIN_USER_IDS", "").replace(" ", "").split(",") if x.isdigit()}
    if not owner_ids:
        logger.warning("ADMIN_USER_IDS is not set: any group admin can change the global threshold, lexicon and strikes.")

    async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
        welcome_text = (
            "🛡️ *Automated Content Moderation Bot*\n"
            "Academic Project by Timur Kharitonov & Danial Kairov\n\n"
            "This bot actively monitors group conversations using our calibrated "
            "*Soft-Voting Ensemble* NLP pipeline.\n\n"
            "*Core Features:*\n"
            "• Real-time toxic message detection & automatic removal\n"
            "• Veiled toxicity & linguistic litotes filtering\n"
            "• Commercial spam & phishing link purging\n"
            "• Progressive 3-strike policy with temporary mutes and bans\n\n"
            "Type `/help` to see all available commands."
        )
        await update.message.reply_text(welcome_text, parse_mode="Markdown")

    async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
        help_text = (
            "📖 *Moderation Bot Commands & Policy*\n\n"
            "*/status* — Inspect engine health, active threshold, and statistics\n"
            "*/stats* — View moderation activity breakdown\n"
            "*/test <text>* — Test any sentence against the NLP model without penalty\n"
            "*/set_threshold <0.50-0.99>* — Update confidence threshold (Admins only)\n"
            "*/ban_word <term>* / */allow_word <term>* — Teach the lexicon new slang (Admins only)\n"
            "*/reset_strikes <user_id>* — Reset strikes, or reply to the user's message (Admins only)\n\n"
            "⚖️ *Strike Escalation Policy:*\n"
            "• Strike 1: Warning notification + message deletion\n"
            "• Strike 2: Second warning + 10-minute temporary mute\n"
            "• Strike 3: Permanent group expulsion"
        )
        await update.message.reply_text(help_text, parse_mode="Markdown")

    async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
        status_msg = (
            "📊 *System Health & Configuration*\n\n"
            f"• *Active Threshold (tau):* `{engine.threshold:.2f}`\n"
            f"• *Production Model:* `Soft-Voting Ensemble (LR + Calibrated SVM)`\n"
            f"• *Total Messages Inspected:* `{engine.stats['total_inspected']}`\n"
            f"• *Toxic Messages Removed:* `{engine.stats['toxic_deleted']}`\n"
            f"• *Spam Messages Purged:* `{engine.stats['spam_purged']}`\n"
            f"• *Total Strikes Issued:* `{engine.stats['strikes_issued']}`\n"
            f"• *Active Strike Trackers:* `{len(engine.strike_records)} users`"
        )
        await update.message.reply_text(status_msg, parse_mode="Markdown")

    async def cmd_test(update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not context.args:
            await update.message.reply_text("Usage: `/test <sentence to classify>`", parse_mode="Markdown")
            return
        query = " ".join(context.args)
        verdict = await engine.evaluate_message(query, user_id=0, username="test_runner")

        badge = {"Normal": "🟢 Normal", "Toxic": "🔴 Toxic", "Spam": "🟡 Spam"}.get(verdict.predicted_label)
        result_text = (
            "🔬 Diagnostic evaluation (no penalty)\n\n"
            f"Verdict: {badge} ({verdict.confidence:.0%})\n"
            f"Categories: {', '.join(verdict.categories) or '-'}\n"
            f"Severity: {verdict.severity}\n"
            f"Why: {'; '.join(verdict.reasons[:3]) or '-'}\n"
            f"Action: {verdict.action}\n"
            f"Latency: {verdict.latency_ms:.2f} ms"
        )
        await update.message.reply_text(result_text)

    async def cmd_set_threshold(update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not await _is_admin(update, context):
            await update.message.reply_text("Only bot admins can change the threshold.")
            return
        if not context.args:
            await update.message.reply_text("Usage: `/set_threshold <0.50 - 0.99>`", parse_mode="Markdown")
            return
        try:
            val = float(context.args[0])
            engine.set_threshold(val)
            await update.message.reply_text(f"✅ Moderation threshold updated to `{val:.2f}`", parse_mode="Markdown")
        except ValueError as e:
            await update.message.reply_text(f"❌ Error: {str(e)}")

    async def _is_admin(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
        """May this user change global settings? Owners only if configured, else group admins (never in private chat)."""
        user = update.effective_user
        if user is None:
            return False
        if owner_ids:
            return user.id in owner_ids
        if update.effective_chat.type == "private":
            return False
        member = await context.bot.get_chat_member(update.effective_chat.id, user.id)
        return member.status in ("administrator", "creator")

    async def cmd_ban_word(update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not context.args or not await _is_admin(update, context):
            await update.message.reply_text("Usage (bot admins): /ban_word <word or phrase>")
            return
        term = " ".join(context.args)
        engine._local_model.add_custom_term(term, "Toxic", 0.85)
        await update.message.reply_text(f"Added '{term}' to the toxic lexicon (active immediately).")

    async def cmd_allow_word(update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not context.args or not await _is_admin(update, context):
            await update.message.reply_text("Usage (bot admins): /allow_word <word or phrase>")
            return
        term = " ".join(context.args)
        engine._local_model.add_allow_term(term)
        await update.message.reply_text(f"'{term}' will no longer be flagged by lexicon rules.")

    async def cmd_reset_strikes(update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not await _is_admin(update, context):
            await update.message.reply_text("Only bot admins can reset strikes.")
            return
        replied = update.message.reply_to_message
        if context.args and context.args[0].isdigit():
            target = int(context.args[0])
        elif replied and replied.from_user:
            target = replied.from_user.id
        else:
            await update.message.reply_text("Usage: /reset_strikes <user_id>, or reply to the user's message.")
            return
        if engine.reset_strikes(target):
            await update.message.reply_text(f"Strikes reset for user {target}.")
        else:
            await update.message.reply_text(f"User {target} has no strike record.")

    async def notify_moderators(update: Update, context: ContextTypes.DEFAULT_TYPE, username: str, text: str) -> int:
        """Private message to the chat's human admins. Telegram delivers it only to admins who pressed /start."""
        chat = update.effective_chat
        if chat.type == "private":
            return 0
        try:
            admins = await context.bot.get_chat_administrators(chat.id)
        except Exception as e:
            logger.error(f"Cannot list chat admins: {e}")
            return 0
        alert = (f"Possible self-harm risk in '{chat.title}' from @{username}. "
                 f"No penalty was applied; please check on them.\n\nMessage: {text[:500]}")
        sent = 0
        for admin in admins:
            if admin.user.is_bot:
                continue
            try:
                await context.bot.send_message(chat_id=admin.user.id, text=alert)
                sent += 1
            except Exception as e:
                logger.warning(f"Could not notify admin {admin.user.id}: {e}")
        return sent

    async def handle_incoming_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
        msg = update.effective_message
        text = (msg.text or msg.caption) if msg else None
        if not text:
            return

        user = update.effective_user
        if user and user.is_bot:
            return
        user_id = user.id if user else 9999
        username = user.username or (user.first_name if user else "user")

        # Group admins are never moderated
        chat = update.effective_chat
        if user and chat and chat.type != "private":
            try:
                member = await context.bot.get_chat_member(chat.id, user.id)
                if member.status in ("administrator", "creator"):
                    return
            except Exception:
                pass

        verdict = await engine.evaluate_message(text, user_id=user_id, username=username)

        if verdict.action in ("WARN_DELETE", "SPAM_PURGE"):
            try:
                # 1. Delete offending message
                await msg.delete()

                # 2. Post notification in group
                cats = ", ".join(verdict.categories) or verdict.predicted_label
                notification = (
                    f"⚠️ Moderation action on @{username}\n"
                    f"{verdict.action_reason}\n"
                    f"({cats}, confidence {verdict.confidence:.0%})"
                )
                await context.bot.send_message(chat_id=update.effective_chat.id, text=notification)
                # 3. Enforce the escalation ladder (requires the bot to be a group admin)
                if verdict.action == "WARN_DELETE" and user and verdict.strike_count == 2:
                    from datetime import datetime, timedelta, timezone
                    from telegram import ChatPermissions
                    await context.bot.restrict_chat_member(
                        chat_id=update.effective_chat.id, user_id=user.id,
                        permissions=ChatPermissions(can_send_messages=False),
                        until_date=datetime.now(timezone.utc) + timedelta(minutes=10))
                elif verdict.action == "WARN_DELETE" and user and verdict.strike_count >= 3:
                    await context.bot.ban_chat_member(chat_id=update.effective_chat.id, user_id=user.id)
            except Exception as e:
                logger.error(f"Failed to execute moderation action: {e}")
        elif verdict.action == "ESCALATE":
            notified = await notify_moderators(update, context, username, text)
            if not notified:
                logger.warning("Self-harm risk message: no moderator could be notified.")
            try:
                await msg.reply_text(
                    "💙 It sounds like you may be going through something difficult. "
                    "You're not alone — please consider talking to someone you trust or a local crisis line."
                    + (" A moderator has been notified." if notified else ""))
            except Exception as e:
                logger.error(f"Failed to send support message: {e}")

    app = ApplicationBuilder().token(token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("test", cmd_test))
    app.add_handler(CommandHandler("set_threshold", cmd_set_threshold))
    app.add_handler(CommandHandler("stats", cmd_status))
    app.add_handler(CommandHandler("ban_word", cmd_ban_word))
    app.add_handler(CommandHandler("allow_word", cmd_allow_word))
    app.add_handler(CommandHandler("reset_strikes", cmd_reset_strikes))
    app.add_handler(MessageHandler((filters.TEXT | filters.CAPTION) & (~filters.COMMAND), handle_incoming_message))

    return app, engine


def load_dotenv(path: str = ".env") -> None:
    """Tiny .env loader (KEY=VALUE lines), so the bot runs without extra dependencies."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    for candidate in (path, os.path.join(root, ".env")):
        if os.path.exists(candidate):
            with open(candidate, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            return


if __name__ == "__main__":
    load_dotenv()
    import argparse
    parser = argparse.ArgumentParser(description="Automated Content Moderation Telegram Bot & Simulator")
    parser.add_argument("--simulate", action="store_true", help="Run the multi-user offline moderation simulation")
    parser.add_argument("--token", type=str, default=os.getenv("TELEGRAM_BOT_TOKEN"), help="Live Telegram bot token")
    parser.add_argument("--threshold", type=float, default=float(os.getenv("MODERATION_THRESHOLD", "0.80")), help="Confidence threshold tau (default: 0.80)")
    args = parser.parse_args()

    if args.simulate or not args.token:
        print("[INFO] Running in Headless Simulation Mode...")
        asyncio.run(run_simulation(threshold=args.threshold))
    else:
        print(f"[INFO] Starting live Telegram Bot polling with threshold tau={args.threshold:.2f}...")
        app, _ = create_telegram_bot_application(token=args.token, threshold=args.threshold)
        app.run_polling()
