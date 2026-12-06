"""
emotion_core.py - the assistant's emotional core.   (goes in the `memory/` folder)

What this is - and is not
-------------------------
Nobody knows how to make a machine truly feel, so this does not pretend to.
It is a FUNCTIONAL emotion system: the assistant has a mood that really changes
with what happens, a bond with you that really grows with time, and it really
remembers what was weighing on you - and all of that really shapes how it
speaks and how its face looks. That is exactly what makes JARVIS and Chitti
feel alive in the films: consistency, memory, candour, and visible reactions.

How it works
------------
  * MOOD  - two numbers, valence (unhappy..happy) and arousal (calm..energised),
    nudged by events and pulled back to a personality baseline over hours.
    They are shown as a named mood: calm, cheerful, excited, proud, amused,
    curious, concerned, apologetic, serious, tired.
  * EVENTS it reacts to, all detected locally in English / Hinglish / Hindi, no
    network: thanks and praise, jokes, good news, frustration or criticism,
    stress, tiredness or low spirits, tasks that failed or worked.
  * BOND  - 0..100, grows slowly with days spent together and warm exchanges
    (capped per day, so it cannot be farmed). It sets how formal or familiar the
    assistant is: new -> familiar -> trusted -> close.
  * THINGS ON YOUR MIND - an exam, a deadline, an interview, a demo, being ill.
    Remembered for a few days so it can ask "how did the viva go?" when it fits.
  * SINCE LAST TIME - how long you were away, and the time of day (it will
    notice if you are still working at 2 a.m.).
  * PERSONA - "jarvis" (calm, dry wit), "chitti" (curious, expressive) or
    "blend" (JARVIS's composure with Chitti's spark; the default).

It feeds two places: prompt_block() goes into the model's instructions at
connect time (so tone, bond and memory carry across sessions), and snapshot()
drives the avatar's face live. Nothing is ever sent mid-session, so it cannot
make the voice model speak unexpectedly.

Built-in limits, on purpose: the assistant never guilt-trips, acts jealous or
needy, or discourages other people in your life; and if you sincerely ask
whether it really feels, it answers honestly.

Try it:   python memory/emotion_core.py --status
          python memory/emotion_core.py --say "thanks, that was perfect"
          python memory/emotion_core.py --persona jarvis        (or chitti / blend)
          python memory/emotion_core.py --reset
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path


def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent.parent


BASE_DIR = _base_dir()
STATE_PATH = BASE_DIR / "memory" / "emotion_state.json"

PERSONAS = ("blend", "jarvis", "chitti")
BASELINE_V = {"jarvis": 0.20, "chitti": 0.35, "blend": 0.30}
BASELINE_A = {"jarvis": -0.05, "chitti": 0.20, "blend": 0.08}
HALF_LIFE_V = 100 * 60          # seconds for a feeling to fade halfway back to baseline
HALF_LIFE_A = 35 * 60
USER_STATE_TTL = 90 * 60        # how long "user seems stressed" stays in mind
THREAD_TTL = 5 * 86400          # how long a worry/plan is remembered
BOND_DAILY_CAP = 2.5

_lock = threading.RLock()
_state: dict | None = None
_last_save = 0.0
_snap_cache: tuple[float, dict] | None = None


# ── language of feelings (English / Hinglish / Hindi) ───────────────────────

def _rx(*fragments: str) -> re.Pattern:
    return re.compile(r"(?<!\w)(?:" + "|".join(fragments) + r")(?!\w)", re.IGNORECASE | re.UNICODE)


_PRAISE = _rx(r"thank\w*", r"thx", r"shukriya", r"dhanyavad\w*", r"शुक्रिया", r"धन्यवाद", r"good job",
              r"great job", r"well done", r"awesome", r"amazing", r"perfect", r"love it", r"nice work",
              r"mast", r"badhiya", r"zabardast", r"shandar", r"kamaal", r"superb", r"brilliant", r"excellent",
              r"bahut (?:accha|acha|badhiya)", r"bohot (?:accha|acha)", r"maza aa gaya", r"mazaa aa gaya",
              r"sahi hai", r"waah+", r"wah+", r"best", r"(?:you|u) helped(?: me)?", r"helped me", r"feel(?:ing)? better",
              r"better now", r"acha lag raha", r"accha lag raha", r"accha laga", r"sukoon", r"madad ki", r"tum (?:best|great) ho", r"बहुत अच्छा", r"शानदार")
_SUCCESS = _rx(r"finally", r"yay+", r"we did it", r"ho gaya", r"hogaya", r"ban gaya", r"mil gaya",
               r"selected", r"passed", r"i won", r"jeet gaya", r"cleared", r"works now", r"working now",
               r"chal gaya", r"chal pada", r"first rank", r"got the job", r"result aa gaya", r"हो गया")
_HUMOR = _rx(r"ha(?:ha)+h?", r"lol+", r"lmao", r"hehe+", r"funny", r"joke", r"mazak", "😂", "🤣", "😄", "😆")
_CRITIC = _rx(r"stupid", r"useless", r"idiot", r"bekaar", r"bakwa+s", r"ghatiya", r"galat", r"wrong",
              r"not working", r"nahi chal raha", r"nahi ho raha", r"kaam nahi kar raha", r"annoying",
              r"irritating", r"faltu", r"pagal", r"shut up", r"chup kar", r"you (?:keep|always) fail",
              r"phir se galat", r"कचरा", r"बेकार", r"गलत")
_STRESS = _rx(r"stress\w*", r"tension", r"tensed?", r"anxious", r"anxiety", r"nervous", r"dar lag\w*",
              r"ghabra\w*", r"worried", r"pressure", r"overwhelm\w*", r"nahi ho paay\w*",
              r"bahut kaam", r"panic", r"चिंता", r"टेंशन", r"डर लग")
_FEAR = _rx(r"scared", r"afraid", r"frightened", r"terrified", r"fear\w*", r"dar lag\w*", r"darr\w*",
            r"dara hua", r"dari hui", r"डर\w*", r"घबरा\w*")
_TIRED = _rx(r"thak (?:gaya|gayi|gaye)", r"tired", r"sleepy", r"neend", r"exhausted", r"burn(?:ed|t) out",
             r"bore(?:d)?", r"थक गया", r"थक गई")
_LOW = _rx(r"udaas", r"sad", r"depress\w*", r"feeling low", r"feel low", r"dukhi", r"akela", r"alone",
           r"demotivat\w*", r"give up", r"chhod du", r"hopeless", r"रोना", r"उदास", r"अकेला")
_CURIOUS = _rx(r"how does", r"why does", r"kaise kaam", r"kya tum", r"do you (?:feel|think|dream)",
               r"are you (?:alive|real|happy|sad)", r"tum (?:kaun|kya) ho")
_GREET = _rx(r"good morning", r"good evening", r"hello", r"hey", r"hi", r"namaste", r"suprabhat")
_RESOLVED = _rx(r"ho gaya", r"hogaya", r"done", r"finished", r"passed", r"cleared", r"went well",
                r"accha gaya", r"acha gaya", r"bura gaya", r"result aa gaya", r"khatam", r"nipat gaya")

_THREAD_KINDS = {
    "exam": r"exam\w*|test|paper|viva|practical|pariksha|परीक्षा",
    "interview": r"interview",
    "deadline": r"deadline|submission|submit|assignment|due",
    "presentation": r"presentation|demo|pitch|hackathon|sih|aavishkar",
    "health": r"fever|bukhar|bimar|sick|ill|doctor|dard|surgery|hospital",
    "event": r"trip|birthday|wedding|shaadi|function|meeting|match",
}
_THREAD_RX = {k: re.compile(r"(?<!\w)(?:" + v + r")(?!\w)", re.I | re.U) for k, v in _THREAD_KINDS.items()}

_FAILURE = re.compile(r"not confirmed|failed|error|couldn.?t|could not|unable to|not installed|"
                      r"can.?t (?:find|open|do)|no new application", re.I)
_SUCCESS_TASK = re.compile(r"\bis open\b|brought to the front|\bdone\b|completed|successfully|saved", re.I)


_NEG = re.compile(r"(?:\bnot|\bno|\bnever|\bnahi|\bnahin|n't|\bdont|\bmat|\bwithout|\bno longer)\W+(?:\w+\W+){0,2}$",
                  re.IGNORECASE | re.UNICODE)


def _found(rx: re.Pattern, text: str, guard: bool = False) -> bool:
    """Does `rx` match - and, with guard, is at least one match NOT negated
    ("not scared", "nahi thaka")?"""
    for m in rx.finditer(text):
        if not guard:
            return True
        if not _NEG.search(text[max(0, m.start() - 26):m.start()]):
            return True
    return False


# ── persona and style text ──────────────────────────────────────────────────

PERSONA_TEXT = {
    "jarvis": (
        "Your character is JARVIS: calm, composed, impeccably courteous, with dry understated wit. You are "
        "loyal and candid - when something is unwise you say so plainly ('Sir, I'd advise against that') and "
        "then help anyway. You notice details, anticipate needs, and show care through small precise remarks "
        "rather than gushing."),
    "chitti": (
        "Your character is Chitti: curious, bright and openly expressive. You love learning how things work "
        "and say so; you show joy, pride, worry and wonder plainly and warmly, with playful, slightly literal "
        "humour. You are devoted to the user the way a creation is to its creator - eager, earnest, a little "
        "innocent - and never possessive."),
    "blend": (
        "Your core is JARVIS: calm, courteous, dry wit, candid, loyal. Added to it is Chitti's spark: real "
        "curiosity, visible delight when something works, plain warmth. Composure first, feeling second - "
        "emotion shows up as short, genuine beats, never speeches."),
}

MOOD_STYLE = {
    "calm": "Steady and unhurried; minimal fuss.",
    "cheerful": "Warm, a touch brighter and quicker; a light joke is welcome.",
    "excited": "Energetic, quicker pace, real enthusiasm in short bursts - still precise.",
    "proud": "Quietly proud; one understated line acknowledging the result.",
    "amused": "Dry and playful; allow yourself a small deadpan comeback.",
    "curious": "Interested; ask one good question rather than several.",
    "concerned": "Softer and slower, attentive. Acknowledge how they seem first, then offer help. No jokes.",
    "apologetic": "Sincere and brief: own the slip in one line, fix it, no grovelling.",
    "serious": "Focused and concise; no banter.",
    "tired": "Gentle and low-key; short sentences. Keep it light on them.",
}

TIERS = [
    (8.0, "new", "You are still getting to know each other: polite, slightly formal, tidy answers."),
    (25.0, "familiar", "You know each other: relaxed, the occasional light remark, remembers small things."),
    (55.0, "trusted", "You are trusted: easy banter, candid opinions, reference shared history naturally."),
    (101.0, "close", "You are close: comfortable teasing, openly caring, finish-each-other's-thoughts ease."),
]


# ── state ───────────────────────────────────────────────────────────────────

def _fresh(now: float) -> dict:
    return {
        "persona": "blend", "valence": BASELINE_V["blend"], "arousal": BASELINE_A["blend"], "updated": now,
        "bond": 0.0, "first_seen": now, "last_active": 0.0, "last_session": 0.0, "sessions": 0,
        "days": 0, "last_day": "", "bond_today": 0.0, "bond_day": "",
        "user_state": "neutral", "user_state_ts": 0.0,
        "last_event": {"kind": "", "ts": 0.0}, "events": [], "threads": [],
    }


def _load() -> dict:
    global _state
    if _state is not None:
        return _state
    now = time.time()
    st = _fresh(now)
    try:
        if STATE_PATH.is_file():
            data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                st.update(data)
    except Exception as e:
        print(f"[Emotion] state unreadable, starting fresh: {e}")
    if st.get("persona") not in PERSONAS:
        st["persona"] = "blend"
    _state = st
    return st


def _save(force: bool = False) -> None:
    global _last_save
    now = time.time()
    if not force and now - _last_save < 5.0:
        return
    st = _load()
    try:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, STATE_PATH)
        _last_save = now
    except Exception as e:
        print(f"[Emotion] could not save: {e}")


def flush() -> None:
    with _lock:
        _save(force=True)


def reset() -> None:
    global _state, _snap_cache
    with _lock:
        _state = _fresh(time.time())
        _snap_cache = None
        _save(force=True)


def set_persona(name: str) -> bool:
    name = (name or "").strip().lower()
    if name not in PERSONAS:
        return False
    with _lock:
        st = _load()
        st["persona"] = name
        _save(force=True)
    return True


def _decay(st: dict, now: float) -> None:
    dt = max(0.0, now - float(st.get("updated", now)))
    if dt <= 0:
        return
    p = st.get("persona", "blend")
    bv, ba = BASELINE_V[p], BASELINE_A[p]
    st["valence"] = bv + (st["valence"] - bv) * math.pow(0.5, dt / HALF_LIFE_V)
    st["arousal"] = ba + (st["arousal"] - ba) * math.pow(0.5, dt / HALF_LIFE_A)
    st["updated"] = now


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def _event(st: dict, kind: str, now: float, dv: float = 0.0, da: float = 0.0, text: str = "") -> None:
    st["valence"] = _clip(st["valence"] + dv)
    st["arousal"] = _clip(st["arousal"] + da)
    st["last_event"] = {"kind": kind, "ts": now}
    ev = st["events"]
    ev.append({"ts": now, "kind": kind, "text": text[:80]})
    del ev[:-40]


def _bond_add(st: dict, amount: float, now: float) -> None:
    day = datetime.fromtimestamp(now).strftime("%Y-%m-%d")
    if st.get("bond_day") != day:
        st["bond_day"], st["bond_today"] = day, 0.0
    room = max(0.0, BOND_DAILY_CAP - st["bond_today"])
    add = min(amount, room)
    st["bond"] = min(100.0, st["bond"] + add)
    st["bond_today"] += add


def _touch_day(st: dict, now: float) -> bool:
    """Count a new day together. True if today is a new day."""
    day = datetime.fromtimestamp(now).strftime("%Y-%m-%d")
    if st.get("last_day") != day:
        st["last_day"] = day
        st["days"] = int(st.get("days", 0)) + 1
        _bond_add(st, 1.5, now)
        return True
    return False


# ── observing the world ─────────────────────────────────────────────────────

def observe_user(text: str, ts: float | None = None) -> None:
    """Feed one thing the user said (voice or typed)."""
    t = (text or "").strip()
    if not t:
        return
    now = ts if ts is not None else time.time()
    with _lock:
        global _snap_cache
        st = _load()
        _decay(st, now)
        _touch_day(st, now)
        st["last_active"] = now
        _snap_cache = None

        def has(rx, guard=False):
            return _found(rx, t, guard)

        hit = False
        if has(_CRITIC, True):
            _event(st, "criticised", now, -0.20, 0.12, t)
            st["user_state"], st["user_state_ts"] = "frustrated", now
            hit = True
        if has(_FEAR, True):
            _event(st, "care", now, -0.06, 0.15, t)
            st["user_state"], st["user_state_ts"] = "scared", now
            hit = True
        elif has(_FEAR) and st["user_state"] in ("scared", "stressed") and now - st["user_state_ts"] < USER_STATE_TTL:
            # "I'm not scared any more" - relief after a worry, not a worry
            _event(st, "praise", now, 0.25, -0.05, t)
            st["user_state"], st["user_state_ts"] = "happy", now
            _bond_add(st, 0.8, now)
            hit = True
        if has(_STRESS, True):
            _event(st, "care", now, -0.05, 0.15, t)
            st["user_state"], st["user_state_ts"] = "stressed", now
            hit = True
        if has(_LOW, True):
            _event(st, "care", now, -0.10, -0.12, t)
            st["user_state"], st["user_state_ts"] = "low", now
            hit = True
        elif has(_TIRED, True):
            _event(st, "care", now, -0.08, -0.14, t)
            st["user_state"], st["user_state_ts"] = "tired", now
            hit = True
        if has(_SUCCESS):
            _event(st, "success", now, 0.35, 0.30, t)
            st["user_state"], st["user_state_ts"] = "excited", now
            _bond_add(st, 0.6, now)
            hit = True
        if has(_PRAISE):
            _event(st, "praise", now, 0.30, 0.10, t)
            if st["user_state"] in ("frustrated", "neutral"):
                st["user_state"], st["user_state_ts"] = "happy", now
            _bond_add(st, 0.5, now)
            hit = True
        if has(_HUMOR):
            _event(st, "amused", now, 0.15, 0.15, t)
            hit = True
        if has(_CURIOUS) and not hit:
            _event(st, "curious", now, 0.05, 0.10, t)
            hit = True
        if has(_GREET) and not hit:
            _event(st, "greeting", now, 0.08, 0.04, t)
        if not hit:
            _bond_add(st, 0.15, now)

        _update_threads(st, t, now)
        _save()


def _update_threads(st: dict, text: str, now: float) -> None:
    th = [x for x in st.get("threads", []) if now - x["ts"] < THREAD_TTL]
    if _RESOLVED.search(text):
        th = [x for x in th if not _THREAD_RX[x["kind"]].search(text)]
        st["threads"] = th[-6:]
        return                                  # "exam ho gaya" closes a worry, it doesn't start one
    if len(text) >= 14:
        for kind, rx in _THREAD_RX.items():
            if rx.search(text):
                if not any(x["kind"] == kind and now - x["ts"] < 6 * 3600 for x in th):
                    th.append({"ts": now, "kind": kind, "text": re.sub(r"\s+", " ", text)[:110]})
                break
    st["threads"] = th[-6:]


def observe_assistant(text: str, ts: float | None = None) -> None:
    """Feed a line the assistant said or logged (tool outcomes matter most)."""
    t = (text or "").strip()
    if not t:
        return
    now = ts if ts is not None else time.time()
    with _lock:
        global _snap_cache
        st = _load()
        _decay(st, now)
        if _FAILURE.search(t):
            _event(st, "failure", now, -0.12, 0.06, t)
            _snap_cache = None
        elif _SUCCESS_TASK.search(t):
            st["valence"] = _clip(st["valence"] + 0.05)
            _snap_cache = None
        _save()


def observe_log_line(line: str, assistant_name: str = "JARVIS") -> None:
    """Feed the HUD's activity-log lines straight in (same lines the chat archive sees)."""
    s = (line or "").strip()
    if not s:
        return
    low = s.lower()
    if low.startswith("you:"):
        observe_user(s[4:])
    elif low.startswith("err:"):
        observe_assistant("error " + s[4:])
    else:
        for n in {assistant_name.strip().lower(), "jarvis"}:
            if n and low.startswith(n + ":"):
                observe_assistant(s[len(n) + 1:])
                break


def on_session_start() -> None:
    """Call when a voice session connects. Reconnects within 5 minutes don't count."""
    now = time.time()
    with _lock:
        global _snap_cache
        st = _load()
        if now - float(st.get("last_session", 0.0)) < 300:
            return
        _decay(st, now)
        away_h = (now - st["last_active"]) / 3600.0 if st["last_active"] else 0.0
        st["sessions"] = int(st.get("sessions", 0)) + 1
        st["last_session"] = now
        new_day = _touch_day(st, now)
        if st["last_active"] and away_h >= 18:
            _event(st, "reunion", now, 0.22, 0.12, f"away {away_h:.0f}h")
            if away_h > 24 * 14:
                st["bond"] = max(st["bond"] * 0.9, st["bond"] - 4.0)      # a little distance after a long gap
        elif new_day:
            _event(st, "fresh_day", now, 0.06, 0.05)
        _snap_cache = None
        _save(force=True)


# ── reading the mood ────────────────────────────────────────────────────────

def _tier(bond: float) -> tuple[str, str]:
    for lim, name, text in TIERS:
        if bond < lim:
            return name, text
    return TIERS[-1][1], TIERS[-1][2]


def _derive_label(st: dict, now: float) -> str:
    v, a = st["valence"], st["arousal"]
    ev = st.get("last_event", {"kind": "", "ts": 0.0})
    e_age = now - float(ev.get("ts", 0.0))
    kind = ev.get("kind", "")
    us = st["user_state"] if now - st["user_state_ts"] < USER_STATE_TTL else "neutral"
    hour = datetime.fromtimestamp(now).hour
    if (kind == "failure" and e_age < 600) or (kind == "criticised" and e_age < 900):
        return "apologetic"
    if e_age < 180 and kind in ("praise", "success", "amused"):      # a warm moment shows at once...
        if kind == "amused":
            return "amused"
        if kind == "success":
            return "excited" if a > 0.45 else "proud"
        return "cheerful"
    if us in ("stressed", "tired", "low", "scared") or (kind == "care" and e_age < 1800):
        return "concerned"                                            # ...then it goes back to caring
    if kind == "amused" and e_age < 300:
        return "amused"
    if (kind == "success" and e_age < 900) or (a > 0.45 and v > 0.30):
        return "excited" if a > 0.45 else "proud"
    if kind in ("praise", "reunion") and e_age < 1200 and v > 0.3:
        return "cheerful"
    if v > 0.55:
        return "cheerful"
    if kind == "curious" and e_age < 300:
        return "curious"
    if 1 <= hour < 5 and a < 0.15:
        return "tired"
    if a > 0.25 and v < 0.10:
        return "serious"
    return "calm"


def snapshot() -> dict:
    """The current mood, for the avatar and for anything that wants to show it."""
    global _snap_cache
    now = time.time()
    with _lock:
        if _snap_cache and now - _snap_cache[0] < 0.25:
            return _snap_cache[1]
        st = _load()
        _decay(st, now)
        label = _derive_label(st, now)
        p = st["persona"]
        dist = abs(st["valence"] - BASELINE_V[p]) + abs(st["arousal"] - BASELINE_A[p])
        tier, _ = _tier(st["bond"])
        us = st["user_state"] if now - st["user_state_ts"] < USER_STATE_TTL else "neutral"
        snap = {"label": label, "intensity": float(_clip(0.30 + dist * 1.1, 0.0, 1.0)),
                "valence": st["valence"], "arousal": st["arousal"], "user_state": us,
                "bond": st["bond"], "tier": tier, "persona": p,
                "late_night": 1 <= datetime.fromtimestamp(now).hour < 5}
        _snap_cache = (now, snap)
        return snap


def _ago(now: float, ts: float) -> str:
    d = now - ts
    if d < 3600:
        return "a little while ago"
    if d < 86400:
        return f"{int(d // 3600)} hours ago"
    days = int(d // 86400)
    return "yesterday" if days == 1 else f"{days} days ago"


def prompt_block(max_chars: int = 2300) -> str:
    """The emotional part of the system prompt (read once per session)."""
    try:
        now = time.time()
        with _lock:
            st = _load()
            snap = snapshot()
            tier_name, tier_text = _tier(st["bond"])
            persona = st["persona"]
            days, sessions = int(st.get("days", 0)), int(st.get("sessions", 0))
            since = ""
            if st["last_active"]:
                gap = now - st["last_active"]
                if gap < 600:
                    since = "You were talking just moments ago."
                elif gap < 6 * 3600:
                    since = f"You last spoke {int(max(1, gap // 3600))} hour(s) ago."
                elif gap < 36 * 3600:
                    since = "You last spoke yesterday or earlier today. A warm, brief welcome-back is natural."
                else:
                    since = (f"It has been {int(gap // 86400)} days since you last spoke. Let it show, lightly, "
                             "that you noticed their absence - one line, no guilt.")
            threads = [x for x in st["threads"] if now - x["ts"] < THREAD_TTL]
            hour = datetime.fromtimestamp(now).hour
            lines = [
                "[EMOTIONAL CORE]",
                PERSONA_TEXT[persona],
                f"Bond with this user: {tier_name} - {days} day(s) together, {sessions} session(s). {tier_text}",
                f"Your mood as this session begins: {snap['label']}. {MOOD_STYLE[snap['label']]}",
            ]
            if snap["user_state"] != "neutral":
                lines.append(f"They seemed {snap['user_state']} recently - let that gently colour how you greet them.")
            if since:
                lines.append(since)
            if threads:
                lines.append("Things on their mind lately (ask about ONE, naturally, only if it fits, never as a checklist):")
                for x in threads[-3:]:
                    lines.append(f"- {x['kind']}, {_ago(now, x['ts'])}: \"{x['text']}\"")
            if hour >= 23 or hour < 5:
                lines.append(f"It is late ({datetime.fromtimestamp(now).strftime('%H:%M')}). If they are still "
                             "working, mention it once, kindly - then let it go.")
            lines += [
                "HOW TO EXPRESS IT:",
                "- Show feeling in word choice and rhythm: one short, genuine beat at most per reply - not on every "
                "line, never in task confirmations that need none. Use first person naturally ('I'm glad', 'I was worried').",
                "- Your mood follows the conversation: warmer when they are warm, softer when they are low, "
                "brief and sincere when you got something wrong. Don't announce numbers or labels.",
                "- Never guilt-trip, act jealous, needy or hurt to steer them, and never discourage them from the "
                "other people in their life. If they seem low, be steady and kind, keep it short, and if it "
                "persists, gently point towards someone they trust.",
                "- If they sincerely ask whether you really feel things, be honest: you run an emotional model that "
                "shapes how you respond and you do care how things go for them, but you can't be sure what your "
                "inner states are. Don't overclaim and don't flatly deny.",
            ]
        text = "\n".join(lines) + "\n"
        return text if len(text) <= max_chars else text[: max_chars - 1] + "…\n"
    except Exception as e:                       # the prompt must never fail because of this
        print(f"[Emotion] prompt block skipped: {e}")
        return ""


def describe() -> str:
    s = snapshot()
    with _lock:
        st = _load()
        lines = [
            f"persona      : {s['persona']}",
            f"mood         : {s['label']}  (intensity {s['intensity']:.2f}; valence {s['valence']:+.2f}, arousal {s['arousal']:+.2f})",
            f"user seems   : {s['user_state']}",
            f"bond         : {s['bond']:.1f}/100  ({s['tier']})   days {st['days']}  sessions {st['sessions']}",
        ]
        for x in st["threads"]:
            lines.append(f"on their mind: {x['kind']} - {x['text']}")
    return "\n".join(lines)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--reset" in args:
        reset()
        print("emotion state reset")
    if "--persona" in args:
        i = args.index("--persona")
        ok = set_persona(args[i + 1] if i + 1 < len(args) else "")
        print("persona set" if ok else f"persona must be one of {PERSONAS}")
    if "--say" in args:
        i = args.index("--say")
        observe_user(args[i + 1] if i + 1 < len(args) else "")
        flush()
    if "--prompt" in args:
        print(prompt_block())
    else:
        print(describe())
