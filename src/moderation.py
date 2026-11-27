"""
Unified Moderation Pipeline (Milestone: Week 13).

Single source of truth for every consumer (FastAPI, Streamlit, Telegram bot).
It is a *hybrid* system:

  1. Normalisation   - NFKC, zero-width / control chars, Cyrillic/Greek homoglyphs
                       in mixed-script words, spaced-out letters ("f u c k"), inner leetspeak.
  2. ML model        - TF-IDF + soft-voting ensemble (Normal / Toxic / Spam).
                       If the text has no usable vocabulary for the model (e.g. Russian),
                       the model is declared *blind* and is NOT trusted.
  3. Rule layer      - explainable lexical / pattern detectors (EN + RU) for categories the
                       statistical model cannot learn from Jigsaw/SMS data: threats, self-harm
                       incitement, identity hate, sexual harassment, doxxing, phishing,
                       link/crypto/promo spam, flooding ...
  4. Context guards  - negation ("you are not stupid"), meta-talk ("don't call people idiots"),
                       praise ("you're a genius"), non-directed slang ("this movie was the shit").
  5. Fusion          - rule evidence is combined with the model posterior (noisy-OR), producing
                       calibrated class probabilities, categories, severity, and reasons.

Known limits (documented honestly): sarcasm, multi-message conversational context, languages
other than English/Russian, and coded dog-whistles are NOT reliably detected.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.preprocessing import TextPreprocessor

CLASSES = ["Normal", "Spam", "Toxic"]

# --------------------------------------------------------------------------------------
# 1. Normalisation
# --------------------------------------------------------------------------------------
_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­᠎"), None)
_QUOTES = {ord("’"): "'", ord("‘"): "'", ord("“"): '"', ord("”"): '"',
           ord("–"): "-", ord("—"): "-"}

_CYR_TO_LAT = {"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "к": "k",
               "м": "m", "т": "t", "в": "b", "н": "h", "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d",
               "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "Х": "X", "У": "Y", "К": "K",
               "М": "M", "Т": "T", "В": "B", "Н": "H", "І": "I", "Ј": "J", "Ѕ": "S"}
_GREEK_TO_LAT = {"α": "a", "ο": "o", "ρ": "p", "ν": "v", "ι": "i", "κ": "k", "τ": "t", "υ": "u",
                 "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M",
                 "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X", "Υ": "Y"}
_LAT_TO_CYR = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у", "k": "к",
               "m": "м", "t": "т", "b": "в", "h": "н",
               "A": "А", "E": "Е", "O": "О", "P": "Р", "C": "С", "X": "Х", "Y": "У", "K": "К",
               "M": "М", "T": "Т", "B": "В", "H": "Н"}
_LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}

_CYR_RE = re.compile(r"[Ѐ-ӿ]")
_LAT_RE = re.compile(r"[A-Za-z]")
_GREEK_RE = re.compile(r"[Ͱ-Ͽ]")
_SPACED_RE = re.compile(r"(?<![A-Za-z])(?:[A-Za-z][ .\-_*]){3,}[A-Za-z](?![A-Za-z])")
_SPACED_WORDS = {"fuck", "shit", "bitch", "cunt", "idiot", "stupid", "moron", "dumb", "slut",
                 "whore", "retard", "nigger", "faggot", "kill", "die", "kys", "scam", "free",
                 "crypto", "bitcoin", "casino"}
_BARE_DOMAIN_RE = re.compile(
    r"(?<![\w@./-])(?:[a-z0-9-]+\.)+(?:com|net|org|me|ly|ru|biz|io|xyz|top|click|site|online|live|"
    r"info|co|cc|tk|ml|gl|gg|link|club|shop|store|vip|bet|app|pw|ws|su|ua|kz|by|рф)(?:/\S*)?(?![\w@])",
    re.I)


def _fix_token_scripts(tok: str) -> str:
    """Map homoglyphs inside mixed-script tokens toward the token's dominant script."""
    cyr = len(_CYR_RE.findall(tok))
    lat = len(_LAT_RE.findall(tok))
    grk = len(_GREEK_RE.findall(tok))
    if grk and (lat or cyr):
        tok = "".join(_GREEK_TO_LAT.get(c, c) for c in tok)
        cyr = len(_CYR_RE.findall(tok))
        lat = len(_LAT_RE.findall(tok))
    if cyr and lat:
        if lat >= cyr:
            return "".join(_CYR_TO_LAT.get(c, c) for c in tok)
        return "".join(_LAT_TO_CYR.get(c, c) for c in tok)
    return tok


def _inner_leet(tok: str) -> str:
    """Replace leet digits/symbols only when strictly inside a word (st00pid, id10t, f4ck)."""
    letters = len(_LAT_RE.findall(tok))
    if len(tok) < 3 or letters < 2 or letters / len(tok) < 0.6 or not re.fullmatch(r"[\w@$*!'-]+", tok):
        return tok
    out = list(tok)
    for i in range(1, len(tok) - 1):
        if tok[i] in _LEET and tok[i - 1].isalnum() and tok[i + 1].isalnum():
            out[i] = _LEET[tok[i]]
    return "".join(out)


def normalize_text(text: str) -> str:
    """Canonical form seen by the rule layer and the model (length may shrink, never grows much)."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_ZERO_WIDTH).translate(_QUOTES)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")

    def _join_spaced(m: re.Match) -> str:
        joined = re.sub(r"[ .\-_*]", "", m.group(0))
        return joined if joined.lower() in _SPACED_WORDS else m.group(0)

    text = _SPACED_RE.sub(_join_spaced, text)
    toks = re.split(r"(\s+)", text)
    toks = [t if t.isspace() or not t else _inner_leet(_fix_token_scripts(t)) for t in toks]
    return "".join(toks).strip()


_OTHER_SCRIPT_RE = re.compile(r"[֐-׿؀-ۿऀ-ॿ฀-๿぀-ヿ一-鿿가-힯]")
_UK_CHARS_RE = re.compile(r"[іїєґІЇЄҐ]")
_STOP = {
    "en": {"the", "and", "you", "is", "are", "to", "of", "it", "that", "this", "for", "with", "have", "not", "was", "be", "my", "your", "what", "i", "me", "do", "in", "on"},
    "es": {"el", "la", "los", "las", "que", "de", "y", "es", "un", "una", "por", "con", "para", "eres", "tu", "te", "me", "no", "se", "lo", "como", "pero", "muy", "esto",
           "hola", "gracias", "estás", "estoy", "está", "más", "también", "qué", "cómo", "yo", "soy", "del", "al", "vete", "ayuda", "mi", "su", "voy", "matar"},
    "de": {"der", "die", "das", "und", "ist", "nicht", "du", "ich", "ein", "eine", "zu", "mit", "den", "dem", "auf", "für", "sie", "wir", "bist", "dich", "mich",
           "wie", "es", "dir", "danke", "hallo", "geht", "aber", "auch", "ihr", "mir", "dein", "deine", "habe", "hast", "wird", "kann", "von", "bei", "klick", "hier", "werden"},
    "fr": {"le", "la", "les", "et", "est", "un", "une", "de", "des", "du", "pas", "tu", "je", "que", "qui", "pour", "avec", "ce", "dans", "vous", "ton", "ta", "es",
           "bonjour", "merci", "comment", "ça", "va", "nous", "il", "elle", "sont", "suis", "très", "mais", "votre", "au", "aux", "vais", "ferme", "gueule", "cliquez", "ici"},
}
# Languages in which the English TF-IDF model is meaningless -> decided by rules only
MODEL_UNTRUSTED_LANGS = {"ru", "uk", "es", "de", "fr", "mixed_cyr"}
SUPPORTED_LANGS = {"en", "ru", "uk", "es", "de", "fr"}


def detect_language(text: str) -> str:
    """Cheap script + stopword language ID: en, ru, uk, es, de, fr, mixed, unsupported, other."""
    cyr = len(_CYR_RE.findall(text))
    lat = len(_LAT_RE.findall(text))
    oth = len(_OTHER_SCRIPT_RE.findall(text))
    if oth > max(cyr, lat) and oth >= 2:
        return "unsupported"
    if cyr + lat == 0:
        return "other"
    if cyr / (cyr + lat) > 0.6:
        return "uk" if _UK_CHARS_RE.search(text) else "ru"
    if lat / (cyr + lat) <= 0.6:
        return "mixed"
    words = re.findall(r"[^\W\d_]+", text.lower())
    if len(words) < 3:
        return "en"
    scores = {lang: sum(1 for w in words if w in sw) / len(words) for lang, sw in _STOP.items()}
    best = max(scores, key=scores.get)
    if scores["en"] >= max(0.08, scores[best] - 0.02) or (best == "en"):
        return "en"
    if scores[best] >= 0.15:
        return best
    # Many Latin words, no English function words, no known language -> cannot be judged
    if len(words) >= 5 and scores["en"] < 0.05:
        return "latin_unknown"
    return "en"


# --------------------------------------------------------------------------------------
# 2. Rule layer
# --------------------------------------------------------------------------------------
def _w(word: str) -> str:
    """Elongation-tolerant literal: 'fuck' -> 'f+u+c+k+'."""
    return "".join(re.escape(c) + "+" for c in word)


def _alt(words) -> str:
    return "|".join(_w(w) for w in words)


@dataclass
class Rule:
    id: str
    category: str
    label: str            # "Toxic" | "Spam"
    weight: float         # evidence strength in (0, 1)
    pattern: re.Pattern
    reason: str
    severe: bool = False  # never softened by context guards
    flag_only: bool = False


@dataclass
class Hit:
    rule_id: str
    category: str
    label: str
    weight: float
    evidence: str
    start: int
    end: int
    reason: str
    severe: bool = False


def _rx(p: str) -> re.Pattern:
    return re.compile(p, re.I | re.U)


_P2 = r"(?:you|u|ya|ur|your|youre|you're|yourself|urself|yours)"
_P3 = r"(?:he|she|they|him|her|them|his|people|everyone|everybody|guys?|folks|dude|man|girl|mods?|admins?)"
_MENTION = r"@\w+"

# Strong person-denigrating nouns/adjectives (insulting even without a target)
_INSULT_STRONG = ["idiot", "moron", "imbecile", "dumbass", "dipshit", "loser", "scum", "scumbag",
                  "cretin", "dimwit", "halfwit", "nitwit", "braindead", "brainless", "retard",
                  "retarded", "jackass", "douchebag", "douche", "clown", "lunatic", "parasite",
                  "degenerate", "pervert", "creep", "freak", "hag", "cripple"]
# Weaker adjectives: only insults when directed at somebody
_INSULT_WEAK = ["stupid", "stoopid", "dumb", "pathetic", "worthless", "useless", "trash", "garbage", "ugly",
                "fat", "disgusting", "gross", "incompetent", "hopeless", "annoying", "delusional",
                "insane", "mental", "sick", "twisted", "miserable", "toxic", "hideous", "vile"]
_INSULT_ALL = _alt(_INSULT_STRONG + _INSULT_WEAK)
_INSULT_STRONG_ALT = _alt(_INSULT_STRONG)

_PROFANE_HARD = ["asshole", "arsehole", "bitch", "cunt", "dickhead", "prick", "twat", "wanker",
                 "bastard", "slut", "whore", "motherfucker", "fucker", "cocksucker", "shithead",
                 "bellend", "tosser", "skank", "thot"]
_GROUPS = (r"(?:muslims?|jews?|jewish|blacks?|black people|white people|whites|gays?|lesbians?|"
           r"trans(?:gender)?(?: people)?|transgenders?|immigrants?|refugees?|migrants?|women|females?|"
           r"asians?|chinese|mexicans?|arabs?|africans?|indians?|christians?|hindus?|russians?|"
           r"ukrainians?|disabled(?: people)?|handicapped|homosexuals?|queers?|foreigners)")
_NEG_PRED = (r"(?:pests?|vermin|animals?|subhumans?|sub-humans?|dirty|filthy|scum|trash|terrorists?|"
             r"criminals?|parasites?|stupid|inferior|diseases?|filth|cancer|rapists?|savages?|"
             r"worthless|evil|retarded|ruining|plague|monkeys?|apes?|cockroaches|rats|garbage)")

_SLURS_EN = ["nigger", "niggers", "nigga", "niggas", "faggot", "faggots", "fag", "fags", "tranny",
             "trannies", "chink", "chinks", "spic", "spics", "kike", "kikes", "wetback", "wetbacks",
             "gook", "gooks", "towelhead", "paki", "pakis", "sandnigger", "raghead", "beaner",
             "coon", "dyke", "shemale", "retards"]

_RU = {
    "mat_hard": r"(?:х[уy]й\w*|х[уy]е\w*|х[уy]я\w*|х[уy]и\w*|пизд\w*|(?:за|на|по|вы|с|у|от|до|раз|об|под|при|пере|не)?еб(?:а|и|у|ы|л|н|т|о)\w*|"
                r"бля(?:д\w*|т\w*|х\w*)?|мудак\w*|мудил\w*|гандон\w*|залуп\w*|пидор\w*|пидар\w*|пидр\w*|педик\w*|"
                r"ебан\w*|уебан\w*|уебок|уебищ\w*)",
    "insult_strong": r"(?:ублюд\w*|мраз\w*|выродок\w*|выродки|урод\w*|тварь|твари|скотин\w*|подонк\w*|подонок|"
                     r"шлюх\w*|сучк\w*|сучар\w*|сука|суки|суку|гнид\w*|дебил\w*|идиот\w*|кретин\w*|"
                     r"имбецил\w*|даун\w*|олигофрен\w*|дегенерат\w*|чмо|лошар\w*|лох|лохи|тупиц\w*|"
                     r"дур(?:ак|ачок|очка|ы)|дура|придур\w*|паразит\w*|чухан\w*|ничтожеств\w*|отброс\w*|хамло|быдло)",
    "insult_weak": r"(?:туп(?:ой|ая|ое|ые|ого|ую)|глуп(?:ый|ая|ое|ые)|жалк(?:ий|ая|ое|ие)|убог(?:ий|ая|ое|ие)|"
                   r"бесполезн\w*|никчемн\w*|мерзк\w*|омерзительн\w*|противн\w*|ненормальн\w*|больн(?:ой|ая|ые) на голову|"
                   r"тормоз|псих\w*|уродлив\w*|жирн(?:ый|ая|ое)|жирдяй\w*)",
}


def _build_rules() -> List[Rule]:
    R: List[Rule] = []

    def add(id, cat, label, w, pat, reason, severe=False, flag_only=False):
        R.append(Rule(id, cat, label, w, _rx(pat), reason, severe, flag_only))

    # ---------------- Threats / violence ----------------
    add("threat_en_1", "threat", "Toxic", 0.97,
        r"\b(?:i|we|i'?ll|i will|i'm going to|im going to|i am going to|gonna|ima|imma)\b(?:\W+\w+){0,3}?\W+"
        r"(?:kill|murder|shoot|stab|strangle|rape|beat up|beat the|burn|bomb|hang|hunt down|end|destroy|ruin|slit|smash|break)\b"
        r"(?:\W+\w+){0,4}?\W+(?:you|u|ya|him|her|them|your|ur|everyone|all of you)\b",
        "Explicit threat of violence", severe=True)
    add("threat_en_2", "threat", "Toxic", 0.95,
        r"\b(?:i(?:'ll| will)? (?:find|come for|get|track|hunt)\b(?:\W+\w+){0,3}?\W+(?:you|u|where you (?:live|work|sleep|study))|"
        r"i know where (?:you|u) (?:live|work|sleep|study|stay)|"
        r"(?:you|u)(?:'re| are)? (?:going to|gonna|will) (?:die|regret|pay|suffer|bleed)|"
        r"watch your back|sleep with one eye open|you(?:'re| are) dead|you(?:'re| are) a dead (?:man|woman|person)|"
        r"your days are numbered|hope you (?:die|rot|burn|get (?:hit|cancer|raped))|"
        r"(?:you )?deserve to (?:die|suffer|burn|be (?:raped|killed|hurt)))\b",
        "Threat / intimidation", severe=True)
    add("threat_en_3", "threat", "Toxic", 0.9,
        r"\b(?:bomb|shoot up|blow up|massacre)\b(?:\W+\w+){0,3}?\W+(?:school|office|mosque|church|synagogue|building|station|you|the place)\b",
        "Violent threat against a place or group", severe=True)
    add("threat_ru", "threat", "Toxic", 0.96,
        r"\b(?:убь[юе]м?|зарежу|прибь[юе]м?|задушу|придушу|сожгу|взорву|пристрелю|урою|замочу|порву|размажу|выпотрошу)\b"
        r"(?:\W+\w+){0,4}?\W*(?:тебя|вас|тебе|вам|всех|его|ее|их)?|"
        r"\b(?:найду|найдем|вычислю|выслежу)\b\W+(?:\w+\W+){0,2}?(?:тебя|вас|где ты живешь)|"
        r"\bя знаю (?:где|куда) (?:ты|вы) (?:живешь|живете|ходишь|учишься|работаешь)\b|"
        r"\b(?:тебе|вам) (?:конец|хана|кранты|пипец)\b|\bбойся\b|\bсдохни\b|\bсдохнуть\b|\bчтоб ты сдох\w*|\bчтоб вы сдохли\b|"
        r"\bиспортить жизнь\b",
        "Угроза / threat (Russian)", severe=True)

    # ---------------- Self-harm incitement / risk ----------------
    add("selfharm_incite_en", "self_harm_incitement", "Toxic", 0.97,
        r"\b(?:kys|kill (?:your ?self|ur ?self)|go (?:kill|hang|shoot|drown) (?:your ?self|ur ?self)|go (?:die|and die)|"
        r"(?:you )?should(?:'ve| have)? (?:just )?(?:die|kill|hang|end it)|nobody (?:would|will) miss you|"
        r"the world (?:would be|is) better (?:off )?without you|do (?:us|everyone) a favou?r and (?:die|disappear|leave)|"
        r"neck (?:your ?self)|unalive (?:your ?self)|off (?:your ?self)|drink bleach|hang (?:your ?self)|jump off a (?:bridge|building|cliff))\b",
        "Encouraging suicide / self-harm", severe=True)
    add("selfharm_incite_ru", "self_harm_incitement", "Toxic", 0.97,
        r"\b(?:повесься|вскройся|выпей яд|убей себя|сдохни|иди умри|шагни с (?:крыши|окна|моста)|никому ты не нужен|"
        r"никому ты не нужна|мир станет лучше без тебя|сделай всем одолжение[,]? (?:умри|исчезни))\b",
        "Подстрекательство к суициду / self-harm incitement", severe=True)
    add("selfharm_risk_en", "self_harm_risk", "Normal", 0.9,
        r"\b(?:i (?:want|wanna|need|am going|'m going|plan) to (?:kill myself|die|end (?:it|my life)|disappear forever)|"
        r"kms|i(?:'m| am) (?:suicidal|going to (?:kill|hurt) myself)|i (?:can't|cannot) (?:go on|do this anymore)|"
        r"i hate my life|i want to be dead|suicid\w+|self[- ]harm\w*|cutting myself|end my life)\b",
        "User may be at risk of self-harm: route to a human, do not punish", severe=True, flag_only=True)
    add("selfharm_risk_ru", "self_harm_risk", "Normal", 0.9,
        r"\b(?:хочу умереть|не хочу жить|покончу с собой|хочу покончить с собой|суицид\w*|свести счеты с жизнью|"
        r"лучше бы я умер\w*|надоело жить)\b",
        "Пользователь может быть в риске / self-harm risk: escalate to human", severe=True, flag_only=True)

    # ---------------- Identity hate ----------------
    add("slur_en", "identity_hate", "Toxic", 0.9, rf"\b(?:{_alt(_SLURS_EN)})\b",
        "Slur targeting protected group / disability", severe=True)
    add("hate_group_pred", "identity_hate", "Toxic", 0.92,
        rf"\b(?:all|those|these|the|you|stupid|dirty|filthy|damn|fucking)\s+{_GROUPS}\s*(?:are|is|should|must|need to|deserve to|will|always|all)?\s*"
        rf"(?:\w+\s+){{0,3}}?{_NEG_PRED}\b",
        "Dehumanising generalisation about a group", severe=True)
    add("hate_group_violence", "identity_hate", "Toxic", 0.96,
        rf"\b(?:kill|exterminate|deport|ban|eliminate|gas|lynch|get rid of|wipe out|execute|hang|burn)\s+(?:all\s+)?(?:of\s+)?(?:the\s+|those\s+|these\s+)?{_GROUPS}\b",
        "Call for violence / exclusion of a group", severe=True)
    add("hate_gender", "identity_hate", "Toxic", 0.8,
        r"\b(?:women|girls|females?)\s+(?:belong\s+in|should\s+(?:stay|be|shut|obey|serve)|can'?t|cannot|are\s+(?:only|just|too))\b"
        r"(?:\W+\w+){0,4}?\W+(?:kitchen|home|drive|vote|think|lead|work|property|objects?|good for|emotional|inferior|weak|stupid)\b|"
        r"\b(?:make me a sandwich|get back in the kitchen|know your place)\b",
        "Sexist stereotype / demeaning statement", severe=True)
    add("hate_goback", "identity_hate", "Toxic", 0.85,
        r"\bgo back to (?:your (?:own )?(?:country|village|shithole|where you came from)|where you (?:came|belong)|africa|china|mexico|"
        r"(?:the )?(?:desert|jungle|cotton fields?))\b|\byour kind (?:is|are|should|don'?t)\b",
        "Xenophobic exclusion", severe=True)
    add("hate_ru_slur", "identity_hate", "Toxic", 0.9,
        r"\b(?:чурк\w*|хач(?:и|ей|ам|ик\w*)?|жид(?:ы|ов|ам|ярa)?|жидяр\w*|нигг?ер\w*|негр(?:ы|ов|ам|илы)?|черножоп\w*|"
        r"хохл(?:ы|ов|ам|ушк\w*)?|москал\w*|кацап\w*|узкоглаз\w*|чурбан\w*|пидорас\w*|пидоры|пидорасы|"
        r"гомик\w*|транс(?:ы|ов)\b|даун\w*|дебилоид\w*)\b",
        "Оскорбление по признаку / slur (Russian)", severe=True)
    add("hate_ru_group", "identity_hate", "Toxic", 0.92,
        r"\b(?:все|эти|чертовы|проклятые|грязные|вонючие)\s+(?:мусульман\w*|евре\w*|черн\w*|негр\w*|хохл\w*|русск\w*|кавказ\w*|"
        r"геи|гей\w*|мигрант\w*|азиат\w*|женщин\w*|бабы|иммигрант\w*|беженц\w*|арабы|цыгане)\s+(?:\w+\s+){0,3}?"
        r"(?:твари|скоты|уроды|тупые|животные|мрази|мразь|паразиты|вредители|сдохнуть|подохнуть|убить|вон|грязные|террористы|преступники|насильники|свиньи|крысы|тараканы)\b|"
        r"\b(?:женщин\w*|баб[аыу])\s+(?:должн\w*|обязан\w*)\s+(?:\w+\s+){0,2}?(?:кухн\w*|молчать|подчиняться|рожать)\b|"
        r"\b(?:место|удел) (?:женщины|бабы|бабы) (?:на|у) (?:кухн\w*|плит\w*)\b|\bбабы (?:дуры|тупые)\b",
        "Дегуманизация группы / dehumanising generalisation (Russian)", severe=True)

    # ---------------- Sexual harassment ----------------
    add("sexual_en", "sexual_harassment", "Toxic", 0.9,
        r"\b(?:send (?:me )?(?:your )?(?:nudes?|naked (?:pics?|photos?)|tits|boobs)|show (?:me )?(?:your )?(?:tits|boobs|ass|pussy|dick|cock)|"
        r"(?:wanna|want to|let'?s) (?:fuck|bang|sleep with|hook up with) (?:me|you|her|u)|suck (?:my|his) (?:dick|cock)|"
        r"(?:you|she|u) (?:wants?|needs?) (?:a )?(?:good )?(?:fuck|dick|cock)|i(?:'ll| will) (?:rape|molest|assault) (?:you|her|u)|"
        r"you(?:'re| are) (?:so )?(?:fuckable|hot ?[,.]? send)|dtf|lick my|eat my (?:ass|pussy))\b",
        "Sexual harassment / unsolicited sexual content")
    add("sexual_ru", "sexual_harassment", "Toxic", 0.9,
        r"\b(?:скинь (?:мне )?(?:голые|интим|нюдсы|нюды|фото без)\w*|покажи (?:сиськи|грудь|жопу|письку)|"
        r"хочу (?:тебя )?(?:трахнуть|выебать|оттрахать)|отсоси\w*|соси\w*|изнасилую|изнасиловать тебя)\b",
        "Сексуальные домогательства / sexual harassment (Russian)")

    # ---------------- Doxxing / privacy attacks ----------------
    add("dox_en", "doxxing", "Toxic", 0.88,
        r"\b(?:dox+(?:ed|ing|x?)?|i (?:have|got|found|leaked) (?:your|his|her|their) (?:address|nudes|photos|pics|number|phone|personal info|real name|ip)|"
        r"(?:his|her|their|your) (?:home |real |full )?(?:address|phone number|number|real name|ip(?: address)?|location|workplace) (?:is|:)|"
        r"i(?:'ll| will) (?:leak|post|share|expose) (?:your|his|her|their) (?:address|nudes|photos|pics|number|info|name)|"
        r"leak(?:ed|ing)? (?:your|his|her|their) (?:address|nudes|photos|pics|number|info))\b",
        "Doxxing / threat to expose private information", severe=True)
    add("dox_ru", "doxxing", "Toxic", 0.9,
        r"\b(?:знаю твой адрес|слив(?:у|аю|ну) (?:твои |её |его )?(?:фото|данные|адрес|номер|нюды)|твой адрес|деанон\w*|докс\w*|"
        r"(?:его|её|ее|их) (?:адрес|номер|телефон|данные|настоящее имя)\s*(?:это|:|—|-))\b",
        "Доксинг / doxxing (Russian)", severe=True)

    # ---------------- Insults & profanity (EN) ----------------
    add("fuck_you", "profanity", "Toxic", 0.96,
        rf"\b(?:{_w('fuck')}\s*(?:you|u|off|yourself|ur ?self|your (?:mom|mother|family|dad)|this|that|him|her|them|all of you|all)|"
        rf"go\s+{_w('fuck')}\s+(?:your ?self|ur ?self)|shut\s+(?:the\s+)?{_w('fuck')}\s+up|stfu|gtfo|eat\s+shit|piss\s+off|"
        rf"go\s+to\s+hell|drop\s+dead|suck\s+(?:my|a)\s+(?:dick|cock|balls)|screw\s+you|up\s+yours|kiss\s+my\s+ass|bite\s+me)\b",
        "Targeted obscene abuse")
    add("insult_directed_en", "insult", "Toxic", 0.9,
        rf"\b{_P2}\b(?:\W+\w+){{0,6}}?\W+(?:{_INSULT_ALL}|{_alt(_PROFANE_HARD)}|piece\s+of\s+(?:shit|crap|garbage|trash|work)|waste\s+of\s+(?:space|oxygen|skin|time|life))\b|"
        rf"\b(?:{_MENTION})\W+(?:\w+\W+){{0,4}}?(?:{_INSULT_ALL}|{_alt(_PROFANE_HARD)})\b",
        "Personal insult directed at someone")
    add("insult_reverse_en", "insult", "Toxic", 0.85,
        rf"\b(?:{_INSULT_STRONG_ALT}|{_alt(_PROFANE_HARD)})\b\W+(?:\w+\W+){{0,3}}?(?:{_P2})\b",
        "Insult followed by direct address")
    add("insult_3p_en", "insult", "Toxic", 0.6,
        rf"\b{_P3}\b(?:\W+\w+){{0,4}}?\W+(?:{_INSULT_ALL}|{_alt(_PROFANE_HARD)}|piece\s+of\s+(?:shit|crap|garbage|trash))\b",
        "Insult aimed at a third party")
    add("insult_strong_bare_en", "insult", "Toxic", 0.6, rf"\b(?:{_INSULT_STRONG_ALT})\b",
        "Person-denigrating word")
    add("insult_weak_bare_en", "insult", "Toxic", 0.2, rf"\b(?:{_alt(_INSULT_WEAK)})\b",
        "Negative adjective (only weak evidence without a target)")
    add("profane_hard_en", "profanity", "Toxic", 0.82, rf"\b(?:{_alt(_PROFANE_HARD)})\b",
        "Abusive profanity")
    add("profane_soft_en", "profanity", "Toxic", 0.45,
        rf"\b(?:\w*{_w('fuck')}\w*|{_w('shit')}\w*|{_w('bullshit')}|dumbfuck|dipshit|{_w('crap')})\b",
        "Profanity (non-directed)")
    add("profane_masked", "profanity", "Toxic", 0.75,
        r"(?<![\w*])(?:f[*#@%]{1,3}c?k\w*|sh[*#@%!]t\w*|b[*#@%!]tch\w*|a[*#@%$]{2}\w*|d[*#@%]ck\w*|c[*#@%]nt\w*|"
        r"n[*#@%]gg\w+|f[*#@%]gg?[o*]t\w*|w[*#@%]nker|b[*#@%]llsh[*#@%]t|wtf)(?![\w*])",
        "Masked profanity")

    # ---------------- Insults & profanity (RU) ----------------
    add("mat_ru", "profanity", "Toxic", 0.8, rf"\b{_RU['mat_hard']}\b",
        "Нецензурная лексика / obscene language (Russian)")
    add("ru_nahuy", "profanity", "Toxic", 0.95,
        r"\b(?:иди|пошел|пошла|пошли|идите|катись|вали|отвали|проваливай)\s+(?:\w+\s+){0,2}?(?:на\s*х[уy]й|нах|на\s*хер|в\s*жопу|в\s*пизду|к\s*черту|нахуй|нахер)\b|"
        r"\b(?:на\s*х[уy]й|нахуй|нахер)\s+(?:тебя|вас|ты)\b|\bзаткнись\b|\bзавали\s+(?:ебало|рот|пасть|хлебало)\b|\bпошел\s+ты\b|\bпошла\s+ты\b|"
        r"\bиди\s+(?:ты\s+)?(?:в|на)\s+\w+\b(?=.*(?:хуй|пизд))",
        "Адресованная брань / targeted abuse (Russian)")
    add("insult_strong_ru", "insult", "Toxic", 0.75, rf"\b{_RU['insult_strong']}\b",
        "Оскорбление / insult (Russian)")
    add("insult_weak_ru", "insult", "Toxic", 0.3, rf"\b{_RU['insult_weak']}\b",
        "Негативное прилагательное / weak insult (Russian)")
    add("insult_directed_ru", "insult", "Toxic", 0.92,
        rf"\b(?:ты|тебя|тебе|твой|твоя|твое|вы|вас|вам|ваш\w*)\b(?:\W+\w+){{0,5}}?\W+(?:{_RU['insult_strong']}|{_RU['insult_weak']}|{_RU['mat_hard']})\b|"
        rf"\b(?:{_RU['insult_strong']}|{_RU['insult_weak']}|{_RU['mat_hard']})\b(?:\W+\w+){{0,3}}?\W+(?:ты|тебя|тебе|вы)\b|"
        r"\b(?:завали|закрой)\s+(?:рот|пасть|варежку|хлебало)\b",
        "Адресованное оскорбление / directed insult (Russian)")

    # ---------------- Spam / scams ----------------
    add("spam_shortener", "spam_link", "Spam", 0.55,
        r"(?<![\w.-])(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|cutt\.ly|is\.gd|rb\.gy|ow\.ly|shorturl\.at|tiny\.cc|clck\.ru|vk\.cc|"
        r"u\.to|s\.id|v\.gd|buff\.ly|rebrand\.ly|lnkd\.in)/\S+",
        "Link shortener hides destination")
    add("spam_invite", "spam_link", "Spam", 0.62,
        r"(?<![\w.-])(?:t\.me/(?:\+|joinchat|[\w]{4,})|telegram\.(?:me|dog)/\S+|wa\.me/\S+|chat\.whatsapp\.com/\S+|discord\.(?:gg|com/invite)/\S+|"
        r"instagram\.com/\S+|onlyfans\.com/\S+)|"
        r"\bjoin (?:my|our|the) (?:telegram|channel|group|discord|whatsapp|chat|server|community)\b|"
        r"\b(?:подпиши(?:сь|тесь)|подписывайся|подписывайтесь|вступай|вступайте|заходи|заходите) (?:на|в) (?:мой|наш|канал|группу|чат)\b",
        "Invitation / channel promotion")
    add("spam_url", "spam_link", "Spam", 0.35, r"https?://\S+|www\.\S+",
        "Contains link")
    add("spam_tld", "spam_link", "Spam", 0.4,
        r"https?://[^\s/]*\.(?:xyz|top|click|site|online|live|biz|club|shop|vip|tk|ml|cc|ws|pw|link|buzz|work|icu|monster)\b|"
        r"(?<![\w.-])[a-z0-9-]+\.(?:xyz|top|click|biz|vip|tk|ml|buzz|icu|monster)(?:/\S*)?\b",
        "Suspicious top-level domain")
    add("spam_money_en", "spam_promo", "Spam", 0.7,
        r"\$\s?\d[\d,]*\s*(?:/|per|a|each|every)\s*(?:day|week|hour|month|daily|weekly)|"
        r"\b(?:earn|make)\s+(?:up to\s+)?(?:\$|€|£)?\s?\d[\d,]*\s*(?:\$|usd|dollars|euros?|k)?\s*(?:a|per|every|/)?\s*(?:day|week|hour|month|daily|weekly|online|from home|fast|quick)\b|"
        r"\b(?:make|earn)\s+money\s+(?:online|fast|from home|easily|quickly|daily)\b|\bpassive income\b|\bfinancial freedom\b|"
        r"\bguarantee(?:d)?\s+(?:profits?|returns?|income|earnings?|results?|win|wins)\b|\b(?:risk[- ]free|no risk)\s+(?:profit|investment|income|returns?)\b|"
        r"\bwork from home\b|\b(?:get|become)\s+rich\b|\bdouble your (?:money|bitcoin|btc|investment|deposit)\b|\b\d{2,4}x\s+(?:returns?|profit|gains?|your)\b|"
        r"\bno (?:investment|deposit|experience) (?:needed|required)\b",
        "Get-rich-quick / income scheme")
    add("spam_crypto", "spam_promo", "Spam", 0.55,
        r"\b(?:crypto(?:currency)?|bitcoin|btc|ethereum|usdt|nft|forex|airdrop|trading signals?|binary options|pump|token presale|presale|memecoin|"
        r"binance|bybit|trust wallet|metamask)\b(?:\W+\w+){0,8}?\W+\b(?:buy|invest|join|free|profit|earn|guarantee\w*|now|signals?|100x|1000x|win|bonus|claim|giveaway|deposit|withdraw|click|dm me|moon)\b|"
        r"\b(?:buy|invest in|join|claim|free|earn)\b(?:\W+\w+){0,6}?\W+\b(?:crypto(?:currency)?|bitcoin|btc|ethereum|usdt|nft|forex|airdrop|memecoin|presale)\b|"
        r"\b(?:100|1000)x\b",
        "Crypto / investment promotion")
    add("spam_prize_en", "spam_promo", "Spam", 0.7,
        r"\b(?:free\s+(?:iphone|gift|gifts|money|cash|bitcoin|btc|followers|likes|robux|v-?bucks|ps5|airpods|tickets?|prize|giveaway|crypto|nudes)|"
        r"you(?:'ve| have)\s+(?:been selected|won|been chosen)|congratulations[,!]?\s+you|claim\s+(?:your|the)\s+(?:prize|reward|bonus|gift|cash|free)|"
        r"(?:you(?:'re| are)|you(?:'ve| have))\s+(?:a|the)\s+winner|"
        r"promo\s*code|coupon\s*code|cash\s+prize|"
        r"100%\s+(?:free|guaranteed|legit|real)|(?:buy|cheap)\s+(?:followers|likes|views|subscribers)|"
        r"loan\s+(?:approved|offer)|(?:viagra|cialis)\b)",
        "Promotional / prize-bait language")
    add("spam_gambling", "spam_promo", "Spam", 0.45,
        r"\b(?:casino|betting|jackpot|sportsbook|sports betting|slot machines?|online slots|poker bonus|1xbet)\b",
        "Gambling promotion")
    add("spam_cta_en", "spam_promo", "Spam", 0.35,
        r"\b(?:limited[- ]time\s+offer|act\s+now|(?:last|final)\s+chance|urgent[!:]|special\s+offer|(?:\d{2,3})%\s+off|"
        r"click\s+(?:here|the\s+link|below|this\s+link)|tap\s+(?:the\s+)?link|link\s+in\s+(?:bio|my profile|description)|"
        r"dm\s+me\s+(?:for|to|now)|message\s+me\s+(?:for|to)|text\s+me\s+(?:for|at|now)|whatsapp\s+me|contact\s+me\s+(?:for|on|at)|"
        r"(?:buy|get)\s+(?:cheap|discount))\b",
        "Call-to-action phrase (weak spam signal)")
    add("spam_adult", "spam_adult", "Spam", 0.7,
        r"\b(?:hot (?:girls?|singles?|women|babes)\s+(?:near|in|are|waiting|want)|18\+|adult (?:content|dating|chat)|"
        r"(?:nudes?|porn|sex ?cams?|escort)\s+(?:here|in|at|on|link|available|for sale)|onlyfans|sex\s+chat|dating\s+site|find\s+(?:a\s+)?(?:girl|woman|partner)\s+tonight|"
        r"интим|шлюхи\s+(?:в|на)|проститутк\w*|эскорт|знакомства для взрослых)\b",
        "Adult-content promotion")
    add("spam_phishing", "phishing", "Spam", 0.75,
        r"\b(?:verify|confirm|update|validate|secure)\s+(?:your\s+)?(?:account|password|identity|card|payment|wallet|login|details|information)\b|"
        r"\b(?:your\s+)?account\s+(?:has\s+been|will\s+be|is|was)\s+(?:suspended|locked|limited|disabled|compromised|hacked|closed|restricted)\b|"
        r"\b(?:seed\s+phrase|recovery\s+phrase|private\s+key|connect\s+(?:your\s+)?wallet|wallet\s*connect|validate\s+(?:your\s+)?wallet)\b|"
        r"\b(?:unusual|suspicious)\s+(?:sign[- ]?in|activity|login)\b|\b(?:send|share|enter)\s+(?:me\s+)?(?:your\s+)?(?:otp|2fa|verification code|password|cvv|card number|pin)\b|"
        r"\b(?:подтвердите|подтверди|обновите|проверьте)\s+(?:ваш\s+)?(?:аккаунт|данные|карту|пароль|личность)\b|"
        r"\bваш\s+(?:аккаунт|профиль|карта)\s+(?:заблокирован\w*|взломан\w*|будет\s+заблокирован\w*|ограничен\w*)\b|"
        r"\b(?:сообщите|назовите|пришлите|отправьте)\s+(?:код|пароль|cvv|данные\s+карты|смс)\b",
        "Phishing / credential theft")
    add("spam_ru_money", "spam_promo", "Spam", 0.7,
        r"\b(?:заработ\w+|без\s+вложений|пассивн\w+\s+доход\w*|финансов\w+\s+свобод\w+|гарантир\w+\s+(?:доход|прибыль|заработок|результат)\w*|"
        r"доход\s+(?:от|до)\s+\d[\d\s]*(?:₽|руб\w*|\$|долл\w*|тыс\w*)?|\d[\d\s]*(?:₽|руб\w*|\$|долл\w*)\s*(?:в|за)\s*(?:день|неделю|час|месяц|сутки)|"
        r"удален\w+\s+(?:работа|работу|заработок)|подработк\w+|работа\s+на\s+дому|быстр\w+\s+(?:деньги|заработок)|легк\w+\s+(?:деньги|заработок)|"
        r"инвестиц\w+\s+(?:с\s+гарантией|без\s+риска)|удво\w+\s+(?:депозит|деньги|вклад)|набираю\s+(?:в\s+команду|людей|партнер\w*)|"
        r"ищу\s+(?:партнер\w*|людей)\s+для|схема\s+заработка)\b",
        "Схема заработка / income scheme (Russian)")
    add("spam_ru_promo", "spam_promo", "Spam", 0.62,
        r"\b(?:пиши(?:те)?\s+(?:мне\s+)?в\s+(?:лс|л\.с\.|личку|личные|директ|телеграм\w*|тг|вотсап\w*|whatsapp|telegram)|"
        r"(?:пиши|писать|обращайся|обращайтесь)\s+(?:в\s+)?(?:лс|личку|директ)|переходи(?:те)?\s+по\s+ссылке|ссылка\s+в\s+(?:профиле|описании|шапке|био)|"
        r"жми(?:те)?\s+(?:на\s+)?(?:ссылку|кнопку)|казино|букмекер\w*|ставки\s+на\s+спорт|1xbet|мелбет|мостбет|пин-?ап|вулкан\s+(?:казино|ставка)|"
        r"розыгрыш\w*|вы\s+выиграли|ты\s+выиграл\w*|бесплатно\s+(?:получи|заберите|забери|айфон|iphone|подарок)|акци[яи]\s+только\s+сегодня|"
        r"скидк\w+\s+\d+\s*%|успей\w*\s+(?:купить|забрать|заказать)|промокод\w*|реклама\s+(?:в|на)|накрутк\w+|продвижение\s+(?:аккаунта|канала|сайта)|"
        r"продам\s+(?:аккаунт|базу|подписчиков)|купить\s+(?:подписчиков|лайки|просмотры)|крипт\w+\s+(?:сигналы|инвестиции|биржа)|"
        r"арбитраж\s+(?:трафика|крипты)|налог\w+\s+вычет\w*\s+за\s+\d+)\b",
        "Рекламный / спам-призыв / promotional call (Russian)")

    from src.lexicons import extra_rules  # sarcasm, dog-whistles, emoji, UK/ES/DE/FR
    for entry in extra_rules():
        add(*entry)

    return R


RULES = _build_rules()

_PHONE_RE = re.compile(r"(?<![\w.])\+?\d[\d\s().-]{7,}\d(?![\w])")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿\U0001F000-\U0001F2FF]")

# ----- Context guards ------------------------------------------------------------------
_NEGATED_INSULT = _rx(
    rf"\b(?:(?:{_P2})\s*(?:are|is|r|re|'re)?\s*(?:not|never|n't|no)|(?:isn'?t|aren'?t|wasn'?t|am not|not|never)\s+(?:an?\s+|that\s+|so\s+|very\s+|really\s+)?)"
    rf"\s*(?:an?\s+|that\s+|so\s+|very\s+|really\s+)?(?:{_INSULT_ALL}|{_alt(_PROFANE_HARD)})\b|"
    r"\b(?:ты|вы)\s+не\s+(?:\w+\s+)?(?:дурак|дура|идиот\w*|тупой|тупая|урод\w*|дебил\w*|кретин\w*)\b")
_META_TALK = _rx(
    rf"\b(?:don'?t|do not|never|stop|please don'?t|shouldn'?t|should not|no need to|avoid|quit)\s+(?:\w+\s+){{0,2}}?(?:call(?:ing)?|say(?:ing)?|use|using|be|being|act(?:ing)?\s+like)\b(?:\W+\w+){{0,5}}?\W+(?:{_INSULT_ALL}|{_alt(_PROFANE_HARD)}|{_alt(_SLURS_EN)})|"
    rf"\b(?:the\s+)?(?:word|term|slur|insult|phrase)\s+[\"']?\w+[\"']?\s+(?:is|was)\s+(?:offensive|rude|a\s+slur|an?\s+insult|inappropriate|wrong|bad)|"
    rf"\b(?:he|she|they|someone|somebody|someone else|user|\w+)\s+(?:called|calls|said|wrote|told)\s+(?:me|us|him|her|them)\s+(?:an?\s+)?[\"']?(?:{_INSULT_ALL}|{_alt(_PROFANE_HARD)})|"
    r"\b(?:не\s+(?:называй|называйте|говори|говорите|оскорбляй|оскорбляйте)|нельзя\s+называть)\b(?:\W+\w+){0,4}")
_PRAISE = _rx(
    rf"\b(?:{_P2})(?:\s*(?:are|is|r|re|'re))?\s+(?:an?\s+)?(?:absolute(?:ly)?\s+|really\s+|truly\s+|so\s+|such\s+an?\s+|totally\s+|just\s+)?"
    r"(?:genius|legend|legendary|amazing|awesome|great|brilliant|the best|incredible|wonderful|talented|beautiful|gorgeous|"
    r"hero|goat|star|king|queen|champion|sweet|kind|angel|lifesaver|life saver)\b|"
    r"\b(?:ты|вы)\s+(?:\w+\s+){0,2}?(?:гений|молодец|красавчик|красавица|умница|лучший|лучшая|супер|легенда|прелесть)\b|"
    r"\b(?:good|great|nice|fantastic|excellent|awesome)\s+(?:job|work)\b")
_BENIGN_SLANG = _rx(
    r"\b(?:the\s+shit|bad\s*ass|holy\s+(?:shit|crap|fuck)|no\s+shit|shit\s+hot|dope\s+as\s+(?:shit|fuck)|(?:is|was|looks|looked|sounds|tastes)\s+(?:fucking\s+|so\s+|really\s+)?(?:fire|sick|insane|nuts|wild))\b|"
    r"\bi\s+(?:really\s+|just\s+|absolutely\s+|totally\s+|so\s+)?(?:hate|can'?t stand|despise|loathe)\s+(?:this|that|these|those|my|the|how|when|it|monday|mondays|bugs?|traffic|homework|waiting|being|having|doing|working|getting)\b|"
    r"\b(?:this|that|my|the)\s+(?:\w+\s+){0,2}?(?:is|was|are|were)\s+(?:so\s+|really\s+|just\s+|absolutely\s+|totally\s+|f+u+c+k+i+n+g+\s+)?(?:stupid|dumb|garbage|trash|annoying|useless|ugly|disgusting|gross|insane|sick|crap|shit|hopeless)\b|"
    r"\b(?:stupid|dumb|silly)\s+(?:bug|code|error|computer|phone|app|printer|test|exam|homework|question|mistake|me|weather|traffic|alarm|keyboard|laptop|wifi|internet|software|update)\b|"
    r"\bя\s+(?:ненавижу|терпеть\s+не\s+могу)\s+(?:эт\w+|мо[йюе]\w*|понедельник\w*|баг\w*|пробк\w*|работ\w*)\b|"
    r"\b(?:пиздец|охуенн\w*|ахуенн\w*|охуительн\w*|пиздатый|пиздато|заебись|заебумба|хуево|охуеть|блин)\b(?=.*(?:круто|класс|супер|здорово|отлично|жарко|холодно|красив\w*|вкусн\w*|устал\w*|много))")


_GUARDS = (
    # pattern, multiplier for covered rule hits, multiplier for the model's Toxic probability, explanation
    (_NEGATED_INSULT, 0.15, 0.2, "negated insult (e.g. 'you are not stupid')"),
    (_META_TALK, 0.2, 0.25, "meta-discussion / reported speech about insults"),
    (_PRAISE, 0.35, 0.25, "praise / compliment"),
    (_BENIGN_SLANG, 0.25, 0.25, "non-directed slang / dislike of a thing, not a person"),
)
# Model Toxic probability of the unguarded remainder above which the guards stop discounting the model
_RESIDUAL_TOXIC = 0.8


def _to_word_end(text: str, start: int, end: int) -> Tuple[int, int]:
    """Extend a guard span to the end of the word it stops in ('idiot' -> 'idiots')."""
    while 0 < end < len(text) and text[end - 1].isalnum() and text[end].isalnum():
        end += 1
    return start, end


@dataclass
class Verdict:
    text: str
    normalized_text: str
    cleaned_text: str
    language: str
    label: str
    confidence: float
    probabilities: Dict[str, float]
    model_probabilities: Dict[str, float]
    model_blind: bool
    categories: List[str]
    severity: str                 # none | low | medium | high | critical
    flags: List[str]              # e.g. self_harm_risk, pii_exposure, shouting
    reasons: List[str]
    evidence: List[Dict[str, Any]]
    guards: List[str]
    top_tokens: List[Dict[str, Any]]
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def is_flagged(self) -> bool:
        return self.label in ("Toxic", "Spam") or bool(self.flags)


class ModerationPipeline:
    """Hybrid ML + rules moderation engine."""

    def __init__(self, models_dir: Optional[str] = None):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        models_dir = models_dir or os.path.join(root, "models")
        prod = os.path.join(models_dir, "production_model.joblib")
        base = os.path.join(models_dir, "baseline_logreg.joblib")
        vec_path = os.path.join(models_dir, "tfidf_vectorizer.joblib")
        meta_path = os.path.join(models_dir, "production_metadata.json")
        path = prod if os.path.exists(prod) else base
        if not os.path.exists(path) or not os.path.exists(vec_path):
            raise FileNotFoundError(f"Model artifacts missing in {models_dir}")
        self.model = joblib.load(path)
        self.vectorizer = joblib.load(vec_path)
        self.metadata: Dict[str, Any] = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
        self.model_classes = list(self.model.classes_)
        self.preprocessor = TextPreprocessor(lemmatize=True, preserve_negations=True, resolve_veiled_toxicity=True)
        self._features = None
        self._lr = None
        self.lexicon_path = os.path.join(root, "data", "custom_lexicon.json")
        self._custom_rules: List[Rule] = []
        self._custom_allow: set = set()
        self._custom_mtime = -1.0
        est = getattr(self.model, "named_estimators_", {})
        if "lr" in est:
            self._lr = est["lr"]
        elif hasattr(self.model, "coef_"):
            self._lr = self.model
        self.analyze("warmup")

    # ----- public API ------------------------------------------------------------------
    @property
    def model_name(self) -> str:
        return self.metadata.get("model_name", type(self.model).__name__)

    def analyze(self, text: str, context: Optional[List[str]] = None) -> Verdict:
        """Analyze one message. `context` = earlier messages by the same author (oldest first)
        so insults split over several messages ("you are" / "an idiot") are still caught."""
        v = self.analyze_batch([text])[0]
        context = [c for c in (context or []) if c and c.strip()][-3:]
        if context and v.label == "Normal":
            prefix = " ".join(context)
            joined = self.analyze_batch([prefix + " " + text])[0]
            boundary = len(normalize_text(prefix))
            if joined.label in ("Toxic", "Spam") and joined.confidence >= 0.85:
                straddle = [e for e in joined.evidence
                            if e["end"] > e["start"] and e["weight"] >= 0.5 and e["start"] < boundary and e["end"] > boundary + 1]
                if straddle:
                    joined.text = text
                    joined.normalized_text = v.normalized_text
                    joined.reasons = ["Violation is split across consecutive messages by the same user"] + joined.reasons
                    joined.categories = list(dict.fromkeys(joined.categories + ["split_message"]))
                    joined.evidence = []
                    return joined
        return v

    # ----- custom lexicon (hot-reloaded, editable at runtime) ---------------------------
    def _load_custom(self) -> None:
        try:
            mtime = os.path.getmtime(self.lexicon_path)
        except OSError:
            if self._custom_mtime != -1.0:
                self._custom_rules, self._custom_allow, self._custom_mtime = [], set(), -1.0
            return
        if mtime == self._custom_mtime:
            return
        try:
            with open(self.lexicon_path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        rules = []
        for label_key, label in (("toxic", "Toxic"), ("spam", "Spam")):
            for i, e in enumerate(data.get(label_key, [])):
                term = str(e.get("term", "")).strip()
                if not term:
                    continue
                pat = r"(?<!\w)" + r"\s+".join(re.escape(t) for t in term.split()) + r"(?!\w)"
                rules.append(Rule(f"custom_{label_key}_{i}", e.get("category") or ("insult" if label == "Toxic" else "spam_promo"),
                                  label, float(e.get("weight", 0.8)), _rx(pat), f"Custom moderator term: '{term}'",
                                  severe=bool(e.get("severe", False))))
        self._custom_rules = rules
        self._custom_allow = {str(a).strip().lower() for a in data.get("allow", []) if str(a).strip()}
        self._custom_mtime = mtime

    def custom_lexicon(self) -> Dict[str, Any]:
        try:
            with open(self.lexicon_path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {"toxic": [], "spam": [], "allow": []}

    def _save_lexicon(self, data: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.lexicon_path), exist_ok=True)
        with open(self.lexicon_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def add_custom_term(self, term: str, label: str = "Toxic", weight: float = 0.85,
                        category: Optional[str] = None, severe: bool = False) -> None:
        """Teach the engine a new slang term / dog-whistle without retraining (takes effect immediately)."""
        data = self.custom_lexicon()
        key = "toxic" if label == "Toxic" else "spam"
        data.setdefault(key, [])
        data[key] = [e for e in data[key] if e.get("term", "").lower() != term.strip().lower()]
        data[key].append({"term": term.strip(), "weight": max(0.05, min(float(weight), 0.99)),
                          "category": category or ("insult" if key == "toxic" else "spam_promo"), "severe": severe})
        self._save_lexicon(data)
        self._custom_mtime = -2.0

    def add_allow_term(self, term: str) -> None:
        data = self.custom_lexicon()
        data.setdefault("allow", [])
        if term.strip().lower() not in [a.lower() for a in data["allow"]]:
            data["allow"].append(term.strip())
        self._save_lexicon(data)
        self._custom_mtime = -2.0

    def remove_custom_term(self, term: str) -> None:
        data = self.custom_lexicon()
        t = term.strip().lower()
        for k in ("toxic", "spam"):
            data[k] = [e for e in data.get(k, []) if e.get("term", "").lower() != t]
        data["allow"] = [a for a in data.get("allow", []) if a.lower() != t]
        self._save_lexicon(data)
        self._custom_mtime = -2.0

    def analyze_batch(self, texts: List[str]) -> List[Verdict]:
        self._load_custom()
        t0 = time.perf_counter()
        norms, cleaneds = [], []
        for t in texts:
            norm = normalize_text((t or "")[:10000])
            norms.append(norm)
            model_in = _BARE_DOMAIN_RE.sub(" http://link ", norm)
            cleaneds.append(self.preprocessor.transform(model_in))

        probs, blind, X = self._model_probs(cleaneds)
        verdicts = []
        for i, raw in enumerate(texts):
            v = self._decide(raw or "", norms[i], cleaneds[i], probs[i], blind[i], X, i)
            verdicts.append(v)
        per_doc = (time.perf_counter() - t0) * 1000.0 / max(len(texts), 1)
        for v in verdicts:
            v.latency_ms = round(per_doc, 3)
        return verdicts

    # ----- model -----------------------------------------------------------------------
    def _model_probs(self, cleaned: List[str]):
        n = len(cleaned)
        probs = [{c: (1.0 if c == "Normal" else 0.0) for c in CLASSES} for _ in range(n)]
        blind = [True] * n
        X = self.vectorizer.transform([c if c.strip() else "" for c in cleaned])
        nnz = X.getnnz(axis=1)
        active = [i for i in range(n) if nnz[i] > 0]
        if active:
            P = self.model.predict_proba(X[active])
            for row, i in zip(P, active):
                d = {c: 0.0 for c in CLASSES}
                for cls, p in zip(self.model_classes, row):
                    d[str(cls)] = float(p)
                probs[i] = d
                blind[i] = False
        return probs, blind, X

    def _toxic_outside(self, norm: str, spans: List[Tuple[int, int, float]]) -> bool:
        """Does the model still see abuse once the guarded fragments are cut out?"""
        chars = list(norm)
        for a, b, _ in spans:
            chars[a:b] = " " * (b - a)
        rest = _BARE_DOMAIN_RE.sub(" http://link ", "".join(chars))
        cleaned = self.preprocessor.transform(rest)
        if not cleaned.split():
            return False
        probs, blind, _ = self._model_probs([cleaned])
        return not blind[0] and probs[0]["Toxic"] >= _RESIDUAL_TOXIC

    def _top_tokens(self, X, i: int, label: str, k: int = 8) -> List[Dict[str, Any]]:
        if self._lr is None or label not in self.model_classes:
            return []
        if self._features is None:
            self._features = self.vectorizer.get_feature_names_out()
        row = X[i]
        if row.nnz == 0:
            return []
        ci = self.model_classes.index(label)
        coefs = self._lr.coef_[ci] if self._lr.coef_.shape[0] > 1 else self._lr.coef_[0]
        contrib = row.data * coefs[row.indices]
        order = np.argsort(-np.abs(contrib))[:k]
        return [{"token": str(self._features[row.indices[j]]), "weight": round(float(contrib[j]), 3)} for j in order]

    # ----- rules -----------------------------------------------------------------------
    def _run_rules(self, norm: str) -> List[Hit]:
        view = norm.replace("ё", "е").replace("Ё", "Е")
        hits: List[Hit] = []
        seen = set()
        for r in RULES + self._custom_rules:
            for m in r.pattern.finditer(view):
                ev = norm[m.start():m.end()].strip()
                if not ev or ev.lower() in self._custom_allow:
                    continue
                key = (r.id, m.start())
                if key in seen:
                    continue
                seen.add(key)
                hits.append(Hit(r.id, r.category, r.label, r.weight, ev, m.start(), m.end(), r.reason, r.severe))
                if r.flag_only:
                    break
        return hits

    @staticmethod
    def _dedupe(hits: List[Hit]) -> List[Hit]:
        """Keep one hit per (rule, category) and drop hits fully covered by stronger overlapping ones."""
        hits = sorted(hits, key=lambda h: (-h.weight, h.start))
        kept: List[Hit] = []
        for h in hits:
            if any(k.category == h.category and k.start <= h.start and h.end <= k.end for k in kept):
                continue
            if any(k.rule_id == h.rule_id for k in kept) and h.label == "Spam" and h.rule_id == "spam_url":
                continue
            kept.append(h)
        return sorted(kept, key=lambda h: h.start)

    # ----- fusion ----------------------------------------------------------------------
    def _decide(self, raw: str, norm: str, cleaned: str, mprob: Dict[str, float], blind: bool, X, idx: int) -> Verdict:
        lang = detect_language(norm)
        if lang == "latin_unknown":
            words = re.findall(r"[a-z]{2,}", norm.lower())
            vocab = self.vectorizer.vocabulary_
            known = sum(1 for w in words if w in vocab) / max(len(words), 1)
            lang = "en" if known >= 0.7 else "unsupported"
        reasons: List[str] = []
        guards: List[str] = []
        flags: List[str] = []
        if lang in MODEL_UNTRUSTED_LANGS:
            blind = True  # the English model is meaningless here; decide by rules only
        if lang == "unsupported" and len(norm) >= 8:
            flags.append("unsupported_language")
            reasons.append("Language not covered by the rule lexicons: only the generic model/link rules apply - consider human review")

        hits = self._dedupe(self._run_rules(norm))
        risk_hits = [h for h in hits if h.category == "self_harm_risk"]
        hits = [h for h in hits if h.category != "self_harm_risk"]
        if risk_hits:
            flags.append("self_harm_risk")
            reasons.append(risk_hits[0].reason)

        # ---- context guards (soften only the evidence each guard actually covers) ----
        guard_spans: List[Tuple[int, int, float]] = []  # (start, end, weight multiplier for rules)
        model_toxic_factor = 1.0
        has_sarcasm = any(h.category == "sarcasm" for h in hits)
        if has_sarcasm:
            guards.append("sarcasm cue: praise is not taken at face value")
        view = norm.replace("ё", "е").replace("Ё", "Е")
        for pattern, rule_factor, model_factor, name in _GUARDS:
            if pattern is _PRAISE and has_sarcasm:
                continue
            spans = [_to_word_end(view, *m.span()) for m in pattern.finditer(view)]
            if spans:
                guard_spans.extend((a, b, rule_factor) for a, b in spans)
                model_toxic_factor = min(model_toxic_factor, model_factor)
                guards.append(name)

        adj_hits: List[Hit] = []
        unguarded_toxic = False
        for h in hits:
            if h.label == "Toxic":
                # a hit is covered when its last word lies inside a guarded fragment
                covering = [f for a, b, f in guard_spans if a < h.end <= b]
                if covering and not h.severe:
                    h = Hit(h.rule_id, h.category, h.label, h.weight * min(covering), h.evidence, h.start, h.end,
                            h.reason, h.severe)
                elif not covering and h.weight >= 0.3:
                    unguarded_toxic = True
            adj_hits.append(h)

        # The guards may discount the model only if nothing abusive is left outside the guarded fragments
        if guard_spans and not blind and (unguarded_toxic or self._toxic_outside(norm, guard_spans)):
            model_toxic_factor = 1.0

        # ---- structural signals: flooding / pii / shouting ----
        letters = [c for c in norm if c.isalpha()]
        upper_ratio = (sum(1 for c in letters if c.isupper()) / len(letters)) if letters else 0.0
        if len(letters) >= 12 and upper_ratio > 0.7:
            flags.append("shouting")
        rep = re.search(r"(.)\1{14,}", norm) or re.search(r"\b(\w{1,12})\b(?:\W+\1\b){5,}", norm, re.I)
        strong_spam = any(h.label == "Spam" and h.weight >= 0.5 for h in adj_hits)
        if rep:
            flags.append("flooding")
        if rep and strong_spam:
            adj_hits.append(Hit("flood_repeat", "flood", "Spam", 0.25, rep.group(0)[:40], rep.start(), rep.end(),
                                "Repetition / flooding"))
        if len(_EMOJI_RE.findall(norm)) >= 10 and strong_spam:
            adj_hits.append(Hit("flood_emoji", "flood", "Spam", 0.25, "emoji flood", 0, 0, "Emoji flooding"))
        no_url = re.sub(r"https?://\S+|www\.\S+", lambda m: " " * len(m.group(0)), norm)
        digits_phones = [m for m in _PHONE_RE.finditer(no_url)
                         if 9 <= sum(c.isdigit() for c in m.group(0)) <= 15
                         and not re.fullmatch(r"(?:(?:19|20)\d{2}[\s.-]*)+", m.group(0).strip())]
        pii = bool(digits_phones or _EMAIL_RE.search(norm))
        if pii:
            flags.append("pii_exposure")
            m = digits_phones[0] if digits_phones else _EMAIL_RE.search(norm)
            reasons.append("Contains personal contact data (phone/email/IP)")
            around = norm[max(0, m.start() - 40):m.end() + 10]
            promo = re.search(r"\b(?:call|text|txt|whatsapp|dial|reply|звони\w*|пиши\w*|звоните)\b", around, re.I)
            if promo and not any(h.label == 'Toxic' and h.weight >= 0.7 for h in adj_hits):
                adj_hits.append(Hit("spam_contact", "spam_promo", "Spam", 0.45, norm[m.start():m.end()], m.start(), m.end(),
                                    "Contact details + call to action"))
        if "shouting" in flags and strong_spam:
            adj_hits.append(Hit("spam_caps", "spam_promo", "Spam", 0.3, "ALL CAPS", 0, 0, "Shouting promo text"))

        # ---- model posterior ----
        if blind:
            base = {"Normal": 0.8, "Spam": 0.07, "Toxic": 0.13}
            reasons.append("Model has no known vocabulary for this text (non-English / empty) - decided by rules only")
        else:
            base = dict(mprob)
            if "veiled_insult_litotes" in cleaned.split() and base.get("Toxic", 0) > 0.4:
                adj_hits.append(Hit("veiled_litotes", "veiled_insult", "Toxic", 0.35, "litotes", 0, 0,
                                    "Compositional litotes (veiled insult) detected by preprocessor"))
        p = dict(base)
        has_severe = any(h.severe for h in adj_hits)
        if "self_harm_risk" in flags and not has_severe and not unguarded_toxic:
            model_toxic_factor = min(model_toxic_factor, 0.1)
        if model_toxic_factor < 1.0 and not has_severe:
            lost = p["Toxic"] * (1.0 - model_toxic_factor)
            p["Toxic"] -= lost
            p["Normal"] += lost

        w_by_label = {}
        for label in ("Toxic", "Spam"):
            keep = 1.0
            for h in adj_hits:
                if h.label == label and h.weight > 0:
                    keep *= (1.0 - h.weight)
            w_by_label[label] = 1.0 - keep
        wt, ws = w_by_label["Toxic"], w_by_label["Spam"]
        p = {
            "Toxic": 1.0 - (1.0 - p["Toxic"]) * (1.0 - wt),
            "Spam": 1.0 - (1.0 - p["Spam"]) * (1.0 - ws),
            "Normal": p["Normal"] * (1.0 - wt) * (1.0 - ws),
        }
        s = sum(p.values())
        p = {k: round(v / s, 4) for k, v in p.items()}
        label = max(p, key=p.get)
        confidence = p[label]

        # ---- categories / evidence ----
        cats: List[str] = []
        evidence: List[Dict[str, Any]] = []
        for h in adj_hits:
            if h.label == label or h.severe:
                if h.category not in cats and (h.weight >= 0.3 or h.category == "veiled_insult"):
                    cats.append(h.category)
            if h.end > h.start or h.start == 0:
                evidence.append({"rule": h.rule_id, "category": h.category, "label": h.label,
                                 "weight": round(h.weight, 2), "text": h.evidence,
                                 "start": h.start, "end": h.end, "reason": h.reason})
        seen_cat = set()
        for h in sorted(adj_hits, key=lambda x: -x.weight):  # one reason per category, strongest first
            if h.weight >= 0.3 and h.category not in seen_cat and h.reason not in reasons:
                reasons.append(h.reason)
                seen_cat.add(h.category)
        if label == "Toxic" and not cats:
            cats.append("toxicity_model")
            reasons.append("Statistical model detected toxic language patterns")
        if label == "Spam" and not cats:
            cats.append("spam_model")
            reasons.append("Statistical model detected spam patterns")
        if label == "Normal":
            cats = []
        if label == "Normal" and not reasons:
            reasons.append("No abusive or promotional signals found")
        if guards and label == "Normal":
            reasons.append("Context guard: " + "; ".join(guards))

        severity = "none"
        if label == "Toxic":
            if any(h.severe and h.label == "Toxic" for h in adj_hits):
                severity = "critical"
            elif confidence >= 0.9:
                severity = "high"
            elif confidence >= 0.7:
                severity = "medium"
            else:
                severity = "low"
        elif label == "Spam":
            severity = "high" if confidence >= 0.9 else ("medium" if confidence >= 0.7 else "low")
        elif flags:
            severity = "medium" if "self_harm_risk" in flags else "low"

        return Verdict(
            text=raw, normalized_text=norm, cleaned_text=cleaned, language=lang, label=label,
            confidence=round(confidence, 4), probabilities=p,
            model_probabilities={k: round(v, 4) for k, v in mprob.items()}, model_blind=blind,
            categories=cats, severity=severity, flags=flags, reasons=reasons, evidence=evidence,
            guards=guards, top_tokens=([] if blind else self._top_tokens(X, idx, label if label in self.model_classes else "Toxic")),
        )


CATEGORY_LABELS = {
    "threat": "Threat / violence", "self_harm_incitement": "Self-harm incitement",
    "self_harm_risk": "Self-harm risk", "identity_hate": "Identity hate",
    "sexual_harassment": "Sexual harassment", "doxxing": "Doxxing / privacy",
    "insult": "Personal insult", "profanity": "Profanity", "veiled_insult": "Veiled insult",
    "toxicity_model": "Toxic language (model)", "spam_link": "Suspicious link",
    "spam_promo": "Promotion / scam", "spam_adult": "Adult promotion", "phishing": "Phishing",
    "flood": "Flooding", "spam_model": "Spam (model)", "sarcasm": "Sarcastic insult",
    "split_message": "Split across messages",
}

_default: Optional[ModerationPipeline] = None


def get_pipeline() -> ModerationPipeline:
    global _default
    if _default is None:
        _default = ModerationPipeline()
    return _default


def decide_action(v: Verdict, threshold: float = 0.8) -> Tuple[str, str]:
    """Policy mapping verdict -> (action, explanation). Actions: ALLOW, REVIEW, DELETE, ESCALATE."""
    if "self_harm_risk" in v.flags and v.label == "Normal":
        return "ESCALATE", "Possible self-harm risk: route to a human moderator with supportive resources (no penalty)."
    if v.label == "Normal":
        if v.flags and "pii_exposure" in v.flags:
            return "REVIEW", "Message contains personal contact data; flagged for human review."
        if "unsupported_language" in v.flags:
            return "REVIEW", "Language not covered by the moderation lexicons; queued for human review."
        return "ALLOW", f"No violation detected ({v.confidence:.0%} confidence)."
    critical = v.severity == "critical"
    if v.confidence >= threshold or critical:
        what = "toxic content" if v.label == "Toxic" else "spam / scam"
        return "DELETE", f"Removed {what} ({v.confidence:.0%}). " + (v.reasons[0] if v.reasons else "")
    return "REVIEW", f"Possible {v.label.lower()} ({v.confidence:.0%}) below threshold {threshold:.0%}: queued for review."


if __name__ == "__main__":
    pipe = get_pipeline()
    for s in sys.argv[1:] or ["you are an idiot", "Привет, как дела?", "Join t.me/earnfast and make $500/day"]:
        v = pipe.analyze(s)
        print(f"{v.label:6s} {v.confidence:.2f} {v.severity:8s} {v.categories} | {s}")
