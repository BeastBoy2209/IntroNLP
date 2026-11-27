"""
Moderation Studio - minimal web UI for the Automated Content Moderation project.
Authors: Timur Kharitonov, Danial Kairov

Run:  streamlit run src/app.py
Three workspaces: Analyze (single message), Batch (many messages / CSV), Chat simulator (strike policy).
Everything is powered by the shared hybrid pipeline in src/moderation.py.
"""
import asyncio
import html
import json
import os
import sys

import pandas as pd
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.moderation import CATEGORY_LABELS, ModerationPipeline, decide_action

st.set_page_config(page_title="Moderation Studio", page_icon="◼", layout="centered")

COLORS = {"Normal": "#15803d", "Toxic": "#b91c1c", "Spam": "#b45309"}
TINTS = {"Normal": "#ecfdf3", "Toxic": "#fef2f2", "Spam": "#fffbeb"}
ACTION_TEXT = {"ALLOW": "Allowed", "REVIEW": "Needs review", "DELETE": "Removed", "ESCALATE": "Escalated to human"}

st.markdown("""
<style>
  .block-container {max-width: 960px; padding-top: 2.2rem;}
  #MainMenu, footer, header [data-testid="stToolbar"] {visibility: hidden;}
  h1 {font-size: 1.6rem !important; font-weight: 650 !important; letter-spacing: -0.02em; margin-bottom: 0;}
  .sub {color: #6b7280; font-size: .95rem; margin: .15rem 0 1.4rem 0;}
  .card {border: 1px solid #e5e7eb; border-radius: 14px; padding: 1.1rem 1.25rem; background: #fff; margin: .9rem 0;}
  .verdict {display: flex; align-items: baseline; justify-content: space-between; gap: 1rem; flex-wrap: wrap;}
  .verdict .label {font-size: 1.7rem; font-weight: 700; letter-spacing: -0.02em;}
  .verdict .action {font-size: .95rem; color: #374151;}
  .meter {height: 6px; border-radius: 99px; background: #eef0f2; margin: .8rem 0 .2rem 0; overflow: hidden;}
  .meter > div {height: 100%; border-radius: 99px;}
  .muted {color: #6b7280; font-size: .85rem;}
  .chip {display: inline-block; padding: 2px 10px; margin: 0 6px 6px 0; border-radius: 99px; font-size: .8rem;
         border: 1px solid #e5e7eb; background: #f9fafb; color: #374151;}
  .chip.bad {background: #fef2f2; border-color: #fecaca; color: #991b1b;}
  .chip.warn {background: #fffbeb; border-color: #fde68a; color: #92400e;}
  .chip.ok {background: #ecfdf3; border-color: #bbf7d0; color: #166534;}
  .text-view {font-size: 1.02rem; line-height: 1.65; white-space: pre-wrap; word-break: break-word;}
  mark.Toxic {background: #fecaca; color: #7f1d1d; border-radius: 4px; padding: 0 3px;}
  mark.Spam  {background: #fde68a; color: #78350f; border-radius: 4px; padding: 0 3px;}
  .bar-row {display: flex; align-items: center; gap: .7rem; margin: .35rem 0; font-size: .88rem;}
  .bar-row .name {width: 56px; color: #374151;}
  .bar-row .track {flex: 1; height: 8px; background: #eef0f2; border-radius: 99px; overflow: hidden;}
  .bar-row .fill {height: 100%; border-radius: 99px;}
  .bar-row .val {width: 48px; text-align: right; color: #6b7280; font-variant-numeric: tabular-nums;}
  ul.why {margin: .3rem 0 0 1.1rem; padding: 0; color: #374151; font-size: .93rem;}
  .stTabs [data-baseweb="tab-list"] {gap: 1.4rem;}
  .stTextArea textarea, .stTextInput input {background: #fff !important; border-radius: 10px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models…")
def load_pipeline() -> ModerationPipeline:
    return ModerationPipeline()


def highlight(v) -> str:
    """Render normalised text with evidence spans highlighted."""
    text = v.normalized_text
    spans = sorted([(e["start"], e["end"], e["label"]) for e in v.evidence if e["end"] > e["start"] and e["weight"] >= 0.3])
    merged = []
    for s, e, lab in spans:
        if merged and s < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e, lab])
    out, pos = [], 0
    for s, e, lab in merged:
        out.append(html.escape(text[pos:s]))
        out.append(f'<mark class="{lab}">{html.escape(text[s:e])}</mark>')
        pos = e
    out.append(html.escape(text[pos:]))
    return "".join(out)


def prob_bars(probs: dict) -> str:
    rows = []
    for name in ("Normal", "Toxic", "Spam"):
        p = probs.get(name, 0.0)
        rows.append(f'<div class="bar-row"><span class="name">{name}</span><span class="track">'
                    f'<span class="fill" style="display:block;width:{p*100:.1f}%;background:{COLORS[name]}"></span></span>'
                    f'<span class="val">{p*100:.1f}%</span></div>')
    return "".join(rows)


def chips(v) -> str:
    out = []
    for c in v.categories:
        cls = "bad" if v.label == "Toxic" else "warn"
        out.append(f'<span class="chip {cls}">{html.escape(CATEGORY_LABELS.get(c, c))}</span>')
    for f in v.flags:
        label = {"self_harm_risk": "Self-harm risk", "pii_exposure": "Personal data", "shouting": "Shouting",
                 "flooding": "Flooding", "unsupported_language": "Unsupported language"}.get(f, f)
        out.append(f'<span class="chip warn">{label}</span>')
    if v.language != "en":
        names = {"ru": "Russian", "uk": "Ukrainian", "es": "Spanish", "de": "German", "fr": "French",
                 "mixed": "Mixed language", "other": "Other", "unsupported": "Unsupported language"}
        out.append(f'<span class="chip">{names.get(v.language, v.language)}</span>')
    return "".join(out)


pipe = load_pipeline()

# ---------------------------------------------------------------- Sidebar (policy only)
with st.sidebar:
    st.markdown("**Policy**")
    tau = st.slider("Removal threshold", 0.50, 0.95, 0.80, 0.05,
                    help="Minimum confidence for automatic removal. Threats, hate and self-harm incitement are always removed.")
    strict = st.toggle("Strict mode", value=False, help="Lower the threshold to 0.55.")
    threshold = 0.55 if strict else tau
    st.caption(f"Effective threshold · **{threshold:.0%}**")
    st.divider()
    st.caption(f"Model · {pipe.model_name}")
    st.caption("Languages · EN, RU, UK, ES, DE, FR")

st.markdown("# Moderation Studio")
st.markdown('<div class="sub">Detects toxic content and spam in real time — with the reason behind every decision.</div>',
            unsafe_allow_html=True)

tab_an, tab_batch, tab_chat, tab_about = st.tabs(["Analyze", "Batch", "Chat simulator", "About"])

# ================================================================ Analyze
EXAMPLES = {
    "Friendly": "Thanks for the help, that fixed it!",
    "Insult": "Why are you so dumb? Nobody asked for your opinion.",
    "Veiled insult": "Honestly, you are not smart enough to understand this topic.",
    "Threat": "I know where you live. Watch your back.",
    "Hate": "All those immigrants are vermin and should go back.",
    "Obfuscated": "you are a st00pid f u c k i n g id10t",
    "Crypto scam": "Join t.me/earnfast — make $500/day, guaranteed 100x profit!",
    "Phishing": "Your account has been suspended. Verify your account now: bit.ly/3xYz",
    "Praise": "u are not smart, u are genius",
    "Distress": "I want to kill myself",
    "Русский · оскорбление": "ты тупой урод, иди отсюда",
    "Русский · спам": "Заработок без вложений, пиши в лс!",
    "Sarcasm": "Oh wow, nice one genius. Nobody asked, cry more.",
    "Español": "Eres un idiota, vete a la mierda",
    "Deutsch": "Du bist ein Arschloch, halt die Fresse",
    "Algospeak": "you should just unalive yourself",
}

with tab_an:
    st.session_state.setdefault("msg", EXAMPLES["Veiled insult"])

    def _pick():
        key = st.session_state.get("ex_pick")
        if key:
            st.session_state["msg"] = EXAMPLES[key]

    st.pills("Examples", list(EXAMPLES), key="ex_pick", on_change=_pick, label_visibility="collapsed")
    text = st.text_area("Message", key="msg", height=110, label_visibility="collapsed",
                        placeholder="Type or paste a message…  (Ctrl/⌘ + Enter to analyze)")
    with st.expander("Earlier messages from the same user (optional context)"):
        ctx_raw = st.text_area("Context", key="ctx", height=80, label_visibility="collapsed",
                               placeholder="One earlier message per line, oldest first. Catches insults split over several messages.")
    context = [l.strip() for l in ctx_raw.splitlines() if l.strip()]

    if text.strip():
        v = pipe.analyze(text, context=context)
        action, why = decide_action(v, threshold)
        color = COLORS[v.label]
        shown_label = {"Normal": "Normal", "Toxic": "Toxic", "Spam": "Spam"}[v.label]
        st.markdown(f"""
<div class="card" style="border-left: 5px solid {color}; background: {TINTS[v.label]};">
  <div class="verdict">
    <span class="label" style="color:{color}">{shown_label}</span>
    <span class="action"><b>{ACTION_TEXT[action]}</b> · {v.confidence:.0%} confidence</span>
  </div>
  <div class="meter"><div style="width:{v.confidence*100:.0f}%; background:{color}"></div></div>
  <div class="muted">{html.escape(why)}</div>
</div>""", unsafe_allow_html=True)

        c_chips = chips(v)
        if c_chips:
            st.markdown(c_chips, unsafe_allow_html=True)

        st.markdown("**Why**")
        items = "".join(f"<li>{html.escape(r)}</li>" for r in dict.fromkeys(v.reasons))
        st.markdown(f'<ul class="why">{items}</ul>', unsafe_allow_html=True)
        if v.guards:
            st.markdown(f'<div class="muted" style="margin-top:.4rem">Context guards applied: '
                        f'{html.escape("; ".join(v.guards))}</div>', unsafe_allow_html=True)

        st.markdown("**Message**")
        st.markdown(f'<div class="card text-view">{highlight(v)}</div>', unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Probabilities**")
            st.markdown(prob_bars(v.probabilities), unsafe_allow_html=True)
        with col_b:
            st.markdown("**Model alone**" + (" · *blind to this text*" if v.model_blind else ""))
            st.markdown(prob_bars(v.model_probabilities), unsafe_allow_html=True)

        with st.expander("Model signals · token contributions"):
            if v.model_blind:
                st.caption("The statistical model has no vocabulary for this text (e.g. non-English), "
                           "so the decision comes from the rule layer.")
            elif v.top_tokens:
                tdf = pd.DataFrame(v.top_tokens).rename(columns={"token": "Token / n-gram", "weight": f"Pushes toward {v.label}"})
                st.dataframe(tdf, width="stretch", hide_index=True)
            st.caption(f"Preprocessed for the model: `{v.cleaned_text or '∅'}` · {v.latency_ms:.2f} ms")
    else:
        st.caption("Enter a message to analyze it.")

# ================================================================ Batch
with tab_batch:
    st.caption("One message per line, or upload a CSV with a `text` column.")
    default = ("Thanks for reviewing the draft!\nyou are a worthless idiot\nFree iPhone! Click bit.ly/3xYz\n"
               "I will find you and hurt you\nПривет, как дела?\nты тупой урод\nThe meeting moved to 5pm")
    up = st.file_uploader("CSV", type=["csv"], label_visibility="collapsed")
    raw = st.text_area("Messages", value=default, height=170, label_visibility="collapsed")
    if st.button("Moderate", type="primary"):
        if up is not None:
            df_in = pd.read_csv(up)
            col = "text" if "text" in df_in.columns else df_in.columns[0]
            lines = df_in[col].dropna().astype(str).tolist()[:5000]
        else:
            lines = [l.strip() for l in raw.splitlines() if l.strip()]
        if lines:
            verdicts = pipe.analyze_batch(lines)
            rows = []
            for v in verdicts:
                a, _ = decide_action(v, threshold)
                rows.append({"Message": v.text, "Label": v.label, "Confidence": v.confidence, "Action": ACTION_TEXT[a],
                             "Category": ", ".join(CATEGORY_LABELS.get(c, c) for c in v.categories) or "—"})
            res = pd.DataFrame(rows)
            n = len(res)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Messages", n)
            m2.metric("Normal", int((res.Label == "Normal").sum()))
            m3.metric("Toxic", int((res.Label == "Toxic").sum()))
            m4.metric("Spam", int((res.Label == "Spam").sum()))
            st.dataframe(res, width="stretch", hide_index=True,
                         column_config={"Confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
                                        "Message": st.column_config.TextColumn(width="medium")})
            st.download_button("Download CSV", res.to_csv(index=False).encode("utf-8"), "moderation_report.csv", "text/csv")
        else:
            st.warning("No messages to process.")

# ================================================================ Chat simulator
with tab_chat:
    st.caption("Simulates the Telegram guardian: remove violations, then warn → 10-minute mute → ban on repeated toxicity.")
    from src.telegram_bot import ModerationEngine

    if "engine" not in st.session_state or st.session_state.get("engine_tau") != threshold:
        old = st.session_state.get("engine")
        eng = ModerationEngine(threshold=threshold, use_api=False)
        if old is not None:
            eng.strike_records = old.strike_records
        st.session_state["engine"], st.session_state["engine_tau"] = eng, threshold
        st.session_state.setdefault("chat_log", [])
    engine = st.session_state["engine"]

    with st.form("chat_form", clear_on_submit=True, border=False):
        col_u, col_m, col_s = st.columns([1.1, 3.4, 0.8])
        user = col_u.selectbox("Sender", ["alice", "bob", "troll_99"], label_visibility="collapsed")
        msg = col_m.text_input("Message", label_visibility="collapsed", placeholder="Send a message as the selected user…")
        sent = col_s.form_submit_button("Send", type="primary", width="stretch")
    if sent and msg.strip():
        uid = {"alice": 101, "bob": 102, "troll_99": 103}[user]
        verdict = asyncio.run(engine.evaluate_message(msg, user_id=uid, username=user))
        st.session_state["chat_log"].append((user, msg, verdict))

    c1, c2 = st.columns([1, 1])
    if c1.button("Run demo scenario"):
        demo = [("alice", "Thanks everyone for the quick fix!"), ("troll_99", "you are a worthless idiot"),
                ("troll_99", "shut up you pathetic loser"), ("bob", "Join t.me/earnfast and make $500/day"),
                ("troll_99", "I know where you live"), ("alice", "Привет всем!")]
        for u, m in demo:
            uid = {"alice": 101, "bob": 102, "troll_99": 103}[u]
            st.session_state["chat_log"].append((u, m, asyncio.run(engine.evaluate_message(m, user_id=uid, username=u))))
    if c2.button("Reset chat"):
        st.session_state["chat_log"] = []
        engine.strike_records.clear()

    for u, m, vd in reversed(st.session_state.get("chat_log", [])):
        removed = vd.action in ("WARN_DELETE", "SPAM_PURGE")
        color = COLORS["Toxic"] if vd.action == "WARN_DELETE" else COLORS["Spam"] if vd.action == "SPAM_PURGE" else (
            "#6b7280" if vd.action == "ESCALATE" else COLORS["Normal"])
        outcome = {"ALLOW": "Delivered", "WARN_DELETE": "Removed", "SPAM_PURGE": "Removed (spam)", "ESCALATE": "Escalated"}[vd.action]
        strikes = f" · strike {vd.strike_count}/3" if vd.action == "WARN_DELETE" else ""
        shown = "<s>" + html.escape(m) + "</s>" if removed else html.escape(m)
        st.markdown(f"""
<div class="card" style="border-left:4px solid {color}; padding:.7rem 1rem; margin:.5rem 0;">
  <div class="muted"><b style="color:#111827">@{html.escape(u)}</b> · <span style="color:{color}"><b>{outcome}</b>{strikes}</span></div>
  <div style="margin:.2rem 0">{shown}</div>
  <div class="muted">{html.escape(vd.action_reason)}</div>
</div>""", unsafe_allow_html=True)

# ================================================================ About
with tab_about:
    st.markdown("**How it works**")
    st.markdown(
        "1. **Normalize** — unicode, hidden characters, look-alike letters, `st00pid`, `f u c k`.\n"
        "2. **Model** — TF-IDF (1–3-grams) + soft-voting ensemble of Logistic Regression and calibrated SVM.\n"
        "3. **Rules** — explainable detectors for threats, self-harm, hate, dog-whistles, harassment, doxxing, phishing, scams, sarcasm cues "
        "(English, Russian, Ukrainian, Spanish, German, French) plus a moderator-editable lexicon.\n"
        "4. **Context guards** — negation, praise, quoting, and non-directed slang reduce false positives.\n"
        "5. **Fuse** — evidence from rules and model is combined into calibrated probabilities and a policy action."
    )
    st.markdown("**Covered categories**")
    st.markdown("".join(f'<span class="chip">{l}</span>' for k, l in CATEGORY_LABELS.items() if not k.endswith("_model")),
                unsafe_allow_html=True)
    ev_path = os.path.join(ROOT, "reports", "pipeline_evaluation.json")
    if os.path.exists(ev_path):
        with open(ev_path, encoding="utf-8") as f:
            ev = json.load(f)
        st.markdown("**Held-out test set (11,376 messages)**")
        st.dataframe(pd.DataFrame({
            "System": ["Model only", "Hybrid pipeline"],
            "Accuracy": [ev["model_only"]["accuracy"], ev["hybrid_pipeline"]["accuracy"]],
            "Macro F1": [ev["model_only"]["macro_f1"], ev["hybrid_pipeline"]["macro_f1"]],
            "Toxic F1": [ev["model_only"]["per_class_f1"]["Toxic"], ev["hybrid_pipeline"]["per_class_f1"]["Toxic"]],
            "Spam F1": [ev["model_only"]["per_class_f1"]["Spam"], ev["hybrid_pipeline"]["per_class_f1"]["Spam"]],
        }), width="stretch", hide_index=True,
            column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["Accuracy", "Macro F1", "Toxic F1", "Spam F1"]})
        st.caption("The test set is English Wikipedia comments + SMS spam, so it cannot measure the extra categories "
                   "(threats, hate, Russian, …); those are covered by the adversarial test suite instead.")
    st.markdown("**Teach the engine new slang** (takes effect immediately, no retraining)")
    with st.form("lex_form", clear_on_submit=True, border=False):
        c1, c2, c3, c4 = st.columns([3, 1.3, 1.2, 1])
        term = c1.text_input("Term", label_visibility="collapsed", placeholder="word or phrase")
        kind = c2.selectbox("Kind", ["Toxic", "Spam", "Allow"], label_visibility="collapsed")
        wt = c3.slider("Strength", 0.3, 0.99, 0.85, 0.05, label_visibility="collapsed")
        add = c4.form_submit_button("Add", width="stretch")
    if add and term.strip():
        if kind == "Allow":
            pipe.add_allow_term(term)
        else:
            pipe.add_custom_term(term, kind, wt)
        st.success(f"Added “{term.strip()}” as {kind.lower()}.")
    lex = pipe.custom_lexicon()
    entries = [(e["term"], "Toxic", e["weight"]) for e in lex.get("toxic", [])] + \
              [(e["term"], "Spam", e["weight"]) for e in lex.get("spam", [])] + [(a, "Allow", None) for a in lex.get("allow", [])]
    if entries:
        st.dataframe(pd.DataFrame(entries, columns=["Term", "Kind", "Strength"]), width="stretch", hide_index=True)
        rm = st.selectbox("Remove a term", [""] + [e[0] for e in entries], label_visibility="collapsed")
        if rm and st.button("Remove"):
            pipe.remove_custom_term(rm)
            st.rerun()

    st.markdown("**Known limits**")
    st.markdown("- Sarcasm is caught only through explicit cues (“nice one genius”, `/s`, “cry more”); deadpan irony is not\n"
                "- Context is limited to the author's last 3 messages, not the whole thread or who is being replied to\n"
                "- Rule lexicons cover EN, RU, UK, ES, DE, FR; other languages are routed to human review\n"
                "- Brand-new slang and dog-whistles need a moderator to add them above (or `/ban_word` in Telegram)\n"
                "- Anything unlisted relies on the English statistical model.")
