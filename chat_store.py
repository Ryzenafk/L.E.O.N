"""
chat_store.py - a permanent, searchable archive of every conversation.

Goes in the `memory/` folder (next to memory_manager.py).

Why this exists
---------------
memory_manager.py remembers FACTS about you ("sister is Ayse", "studies FYIT").
It does not keep the conversations themselves, so L.E.O.N could not answer
"what did I ask you yesterday about Snapchat?" or "which chat was the SQL
practical in?". This module keeps exactly that, and keeps it forever:

    * every message you and the assistant exchange is written to a local SQLite
      file (memory/chats.db), word for word, with its date and time;
    * messages are grouped into CHATS: a pause of more than GAP_SECONDS (45 min)
      starts a new chat, or you press "+ NEW CHAT" in the history panel;
    * every chat gets a short topic TITLE and a 1-2 sentence SUMMARY, written in
      the background by the same Gemini model the app already uses, in the
      language you spoke (Hinglish stays Hinglish). Until that arrives it has a
      quick title cut from your first message, so the sidebar is never blank;
    * everything is full-text indexed (SQLite FTS5), so a keyword finds the exact
      message, in any chat, in milliseconds - nothing is ever "forgotten" or
      trimmed, however large the archive grows;
    * the assistant reaches into it with the `recall_chats` tool, and every new
      session starts with a short index of your most recent chats in its prompt.

The model cannot hold hundreds of old chats in its head at once, so "remembers
everything" is done the way it actually scales: a perfect archive + search +
an index it is told to consult before ever saying "I don't remember".

Nothing leaves your machine except the few messages sent to Gemini to write a
title and summary (the same model/key you already use). Delete a chat in the
panel and its messages are gone from the file.
"""

from __future__ import annotations

import queue
import re
import sqlite3
import sys
import threading
import time
import unicodedata
from datetime import datetime
from pathlib import Path


def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent.parent


BASE_DIR = _base_dir()
DB_PATH = BASE_DIR / "memory" / "chats.db"

GAP_SECONDS = 45 * 60        # a pause this long ends a chat; the next message starts a new one
DIGEST_EVERY = 8             # re-write title/summary after this many new messages
MAX_TEXT = 6000              # one message is never stored longer than this
_DUP_WINDOW = 2.5            # seconds: the same line twice in a row is one line

_lock = threading.RLock()
_conn: sqlite3.Connection | None = None
HAS_FTS = True

_active_id: int | None = None
_active_ts: float = 0.0
_force_new = False
_last_line: tuple[str, str, float] = ("", "", 0.0)

# language-model hook (set_llm); default = the app's own core.gemini
_llm_json = None


# ── database ────────────────────────────────────────────────────────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT    NOT NULL DEFAULT '',
    title_src     TEXT    NOT NULL DEFAULT 'quick',     -- quick | auto | user
    summary       TEXT    NOT NULL DEFAULT '',
    topics        TEXT    NOT NULL DEFAULT '',
    created       REAL    NOT NULL,
    updated       REAL    NOT NULL,
    msg_count     INTEGER NOT NULL DEFAULT 0,
    digest_count  INTEGER NOT NULL DEFAULT 0,           -- msg_count when the summary was last written
    pinned        INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS messages (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    conv_id  INTEGER NOT NULL,
    ts       REAL    NOT NULL,
    role     TEXT    NOT NULL,                          -- user | assistant
    text     TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conv_id, id);
CREATE INDEX IF NOT EXISTS idx_conv_upd ON conversations(pinned DESC, updated DESC);
"""

_FTS = """
CREATE VIRTUAL TABLE IF NOT EXISTS msg_fts USING fts5(
    text, content='messages', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE IF NOT EXISTS conv_fts USING fts5(
    title, summary, topics, content='conversations', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER IF NOT EXISTS msg_ai AFTER INSERT ON messages BEGIN
    INSERT INTO msg_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS msg_ad AFTER DELETE ON messages BEGIN
    INSERT INTO msg_fts(msg_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS conv_ai AFTER INSERT ON conversations BEGIN
    INSERT INTO conv_fts(rowid, title, summary, topics)
    VALUES (new.id, new.title, new.summary, new.topics);
END;
CREATE TRIGGER IF NOT EXISTS conv_ad AFTER DELETE ON conversations BEGIN
    INSERT INTO conv_fts(conv_fts, rowid, title, summary, topics)
    VALUES ('delete', old.id, old.title, old.summary, old.topics);
END;
CREATE TRIGGER IF NOT EXISTS conv_au AFTER UPDATE OF title, summary, topics ON conversations BEGIN
    INSERT INTO conv_fts(conv_fts, rowid, title, summary, topics)
    VALUES ('delete', old.id, old.title, old.summary, old.topics);
    INSERT INTO conv_fts(rowid, title, summary, topics)
    VALUES (new.id, new.title, new.summary, new.topics);
END;
"""


def _db() -> sqlite3.Connection:
    """The one shared connection, opened (and the schema created) on first use."""
    global _conn, HAS_FTS
    if _conn is not None:
        return _conn
    with _lock:
        if _conn is not None:
            return _conn
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=10)
        c.row_factory = sqlite3.Row
        try:
            c.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass
        c.execute("PRAGMA synchronous=NORMAL")
        c.executescript(_SCHEMA)
        try:
            c.executescript(_FTS)
            HAS_FTS = True
        except sqlite3.OperationalError:
            HAS_FTS = False            # very old SQLite: plain LIKE search instead
        c.commit()
        _conn = c
        return c


def close() -> None:
    global _conn
    with _lock:
        if _conn is not None:
            try:
                _conn.commit()
                _conn.close()
            except Exception:
                pass
            _conn = None


def rebuild_index() -> None:
    """Rebuild the search index from scratch (safe to run any time)."""
    with _lock:
        c = _db()
        if HAS_FTS:
            c.execute("INSERT INTO msg_fts(msg_fts) VALUES ('rebuild')")
            c.execute("INSERT INTO conv_fts(conv_fts) VALUES ('rebuild')")
            c.commit()


# ── helpers ─────────────────────────────────────────────────────────────────

_STOP = set("""
a an the is are was were am be been do does did done have has had i me my mine we us our you your
it its this that these those to of in on at for from with about into over and or but if so as
what which who whom when where why how can could would should will shall may might please tell
show give find search recall remember remembered ask asked asking said say saying told talk talked
talking chat chats conversation conversations earlier before last time yesterday today ago previous
past old again
mujhe mujhko main maine mera meri mere hum humne tum tumne aap aapne wo woh ye yeh kya kyu kyun
kaise kab kahan kaun kis kisi koi ka ki ke ko se me mein par pe aur ya bhi hi tha thi the hai hain
ho hu hun tha puchha pucha poocha bola bataya batao bata bolo yaad purani purane pehle pichle
pichhli kal aaj chat baat baatein
""".split())


def _fmt_dt(ts: float, with_time: bool = True) -> str:
    d = datetime.fromtimestamp(ts)
    return d.strftime("%a %d %b %Y, %H:%M") if with_time else d.strftime("%a %d %b %Y")


def _clean(text: str) -> str:
    text = (text or "").replace("\x00", " ").strip()
    text = re.sub(r"[ \t]+", " ", text)
    return text[:MAX_TEXT]


def _quick_title(text: str) -> str:
    """A title good enough to show until the model has written a real one."""
    t = re.sub(r"https?://\S+", "", text or "")
    t = re.sub(r"[^\w\s'’-]", " ", t, flags=re.UNICODE)
    words = t.split()
    while words and words[0].lower() in ("hey", "hi", "hello", "ok", "okay", "please", "so", "um"):
        words.pop(0)
    title = " ".join(words[:7]).strip()
    if not title:
        return "New chat"
    return title[:1].upper() + title[1:]


def _split_words(text: str) -> list[str]:
    """Words as a person sees them. Python's \\w drops the combining marks of
    Hindi/Indic scripts (vowel signs, viramas), which would shred 'स्पेन' into
    single letters - so marks are kept as part of the word."""
    words, cur = [], []
    for ch in text or "":
        if ch.isalnum() or ch == "_" or unicodedata.category(ch)[0] == "M":
            cur.append(ch)
        elif cur:
            words.append("".join(cur))
            cur = []
    if cur:
        words.append("".join(cur))
    return words


def _tokens(query: str) -> list[str]:
    toks = [t.lower() for t in _split_words(query)]
    keep = [t for t in toks if t not in _STOP and (len(t) > 1 or t.isdigit())]
    return keep or [t for t in toks if len(t) > 1][:4]


def _needs_like(tokens: list[str]) -> bool:
    """FTS5's tokenizer splits Indic words at their combining marks, so a word
    containing one is matched with a plain substring search instead."""
    return any(unicodedata.category(ch)[0] == "M" for t in tokens for ch in t)


def _fts_query(tokens: list[str], mode: str) -> str:
    quoted = [f'"{t}"*' for t in tokens]
    return (" AND " if mode == "and" else " OR ").join(quoted)


# ── writing ─────────────────────────────────────────────────────────────────

def set_llm(fn) -> None:
    """Optional: fn(prompt: str) -> dict | None. Default is core.gemini.as_json."""
    global _llm_json
    _llm_json = fn


def _new_conv_locked(ts: float) -> int:
    cur = _db().execute(
        "INSERT INTO conversations(title, title_src, created, updated) VALUES ('', 'quick', ?, ?)",
        (ts, ts))
    return int(cur.lastrowid)


def _resolve_active_locked(now: float) -> int:
    """Which chat does a message arriving `now` belong to?"""
    global _active_id, _active_ts, _force_new
    c = _db()
    if _force_new:
        _force_new = False
        if _active_id is not None:
            _queue_digest(_active_id)
        _active_id = None
    if _active_id is None:
        row = c.execute("SELECT id, updated FROM conversations ORDER BY updated DESC LIMIT 1").fetchone()
        if row is not None and now - float(row["updated"]) <= GAP_SECONDS:
            _active_id, _active_ts = int(row["id"]), float(row["updated"])
        else:
            _active_id, _active_ts = _new_conv_locked(now), now
    elif now - _active_ts > GAP_SECONDS:
        _queue_digest(_active_id)              # the old chat is finished: summarise it
        _active_id, _active_ts = _new_conv_locked(now), now
    return _active_id


def record(role: str, text: str, ts: float | None = None) -> int | None:
    """Save one message. role is 'user' or 'assistant'. Returns the chat id."""
    global _active_ts, _last_line
    text = _clean(text)
    if not text or role not in ("user", "assistant"):
        return None
    now = ts if ts is not None else time.time()
    with _lock:
        if _last_line[0] == role and _last_line[1] == text and now - _last_line[2] < _DUP_WINDOW:
            return _active_id                  # same line logged twice
        _last_line = (role, text, now)
        c = _db()
        cid = _resolve_active_locked(now)
        c.execute("INSERT INTO messages(conv_id, ts, role, text) VALUES (?,?,?,?)",
                  (cid, now, role, text))
        row = c.execute("SELECT title, title_src, msg_count, digest_count FROM conversations WHERE id=?",
                        (cid,)).fetchone()
        count = int(row["msg_count"]) + 1
        upd = {"updated": now, "msg_count": count}
        if not row["title"] and role == "user":
            upd["title"] = _quick_title(text)
        c.execute("UPDATE conversations SET " + ", ".join(f"{k}=?" for k in upd) + " WHERE id=?",
                  (*upd.values(), cid))
        c.commit()
        _active_ts = now
        need = (count == 2) or (count - int(row["digest_count"]) >= DIGEST_EVERY)
    if need:
        _queue_digest(cid)
    return cid


def record_log_line(line: str, assistant_name: str = "JARVIS") -> int | None:
    """Feed the HUD's activity-log lines straight in. 'You: ...' is the user,
    '<ASSISTANT>: ...' is the assistant; SYS:/ERR: lines are ignored."""
    s = (line or "").strip()
    if not s:
        return None
    low = s.lower()
    if low.startswith("you:"):
        return record("user", s[4:])
    names = {assistant_name.strip().lower(), "jarvis"}
    for n in names:
        if n and low.startswith(n + ":"):
            return record("assistant", s[len(n) + 1:])
    return None


def new_chat() -> None:
    """The next message starts a fresh chat."""
    global _force_new
    with _lock:
        _force_new = True


def rename(conv_id: int, title: str) -> None:
    title = _clean(title)[:120]
    if not title:
        return
    with _lock:
        c = _db()
        c.execute("UPDATE conversations SET title=?, title_src='user' WHERE id=?", (title, conv_id))
        c.commit()


def set_pinned(conv_id: int, pinned: bool) -> None:
    with _lock:
        c = _db()
        c.execute("UPDATE conversations SET pinned=? WHERE id=?", (1 if pinned else 0, conv_id))
        c.commit()


def delete(conv_id: int) -> None:
    global _active_id
    with _lock:
        c = _db()
        c.execute("DELETE FROM messages WHERE conv_id=?", (conv_id,))
        c.execute("DELETE FROM conversations WHERE id=?", (conv_id,))
        c.commit()
        if _active_id == conv_id:
            _active_id = None


def delete_everything() -> None:
    global _active_id
    with _lock:
        c = _db()
        c.execute("DELETE FROM messages")
        c.execute("DELETE FROM conversations")
        c.commit()
        if HAS_FTS:
            rebuild_index()
        _active_id = None


# ── titles and summaries (background) ───────────────────────────────────────

_jobs: "queue.Queue[int]" = queue.Queue()
_queued: set[int] = set()
_worker: threading.Thread | None = None
_JOB_GAP = 3.0                 # seconds between model calls


def _queue_digest(conv_id: int | None) -> None:
    global _worker
    if conv_id is None:
        return
    with _lock:
        if conv_id in _queued:
            return
        _queued.add(conv_id)
        _jobs.put(conv_id)
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_work, name="chat-digest", daemon=True)
            _worker.start()


def catch_up(limit: int = 25) -> None:
    """Queue titles/summaries for older chats that never got one (call once at start)."""
    with _lock:
        rows = _db().execute(
            "SELECT id FROM conversations WHERE msg_count >= 2 AND digest_count < msg_count "
            "AND title_src != 'user' ORDER BY updated DESC LIMIT ?", (limit,)).fetchall()
    for r in rows:
        _queue_digest(int(r["id"]))


_DIGEST_PROMPT = (
    "You are filing a saved conversation between a user and their voice assistant.\n"
    "Reply with ONLY a JSON object, no prose, no code fences:\n"
    '{"title": "...", "summary": "...", "topics": ["...", "..."]}\n'
    "Rules:\n"
    "- title: 3 to 6 words naming the specific subject (never just 'Chat' or 'Conversation').\n"
    "- summary: 1 or 2 plain sentences: what the user asked or decided and what came of it. "
    "Keep concrete names, numbers, apps, files and dates that were mentioned.\n"
    "- topics: up to 6 short keywords someone could search for later.\n"
    "- Write title and summary in the SAME language and script the user mainly used "
    "(Hinglish written in Latin letters stays Hinglish).\n\n"
    "CONVERSATION:\n"
)


def _call_llm(prompt: str):
    if _llm_json is not None:
        return _llm_json(prompt)
    try:
        from core import gemini
        return gemini.as_json(prompt, tier=gemini.FAST, timeout_ms=25_000, default=None)
    except Exception:
        return None


def _transcript_for_digest(conv_id: int) -> str:
    c = _db()
    rows = c.execute("SELECT role, text FROM messages WHERE conv_id=? ORDER BY id", (conv_id,)).fetchall()
    if len(rows) > 44:
        rows = rows[:12] + rows[-32:]
    out = []
    for r in rows:
        who = "User" if r["role"] == "user" else "Assistant"
        out.append(f"{who}: {r['text'][:360]}")
    return "\n".join(out)


def digest_now(conv_id: int) -> bool:
    """Write the title/summary/topics for one chat. True if the model answered."""
    with _lock:
        row = _db().execute("SELECT msg_count, title_src FROM conversations WHERE id=?",
                            (conv_id,)).fetchone()
        if row is None or int(row["msg_count"]) < 2:
            return False
        count, src = int(row["msg_count"]), row["title_src"]
        transcript = _transcript_for_digest(conv_id)
    data = _call_llm(_DIGEST_PROMPT + transcript)
    if not isinstance(data, dict):
        return False
    title = _clean(str(data.get("title") or ""))[:90]
    summary = _clean(str(data.get("summary") or ""))[:600]
    topics = data.get("topics") or []
    if isinstance(topics, str):
        topics = [topics]
    topics_s = ", ".join(str(t).strip() for t in topics if str(t).strip())[:200]
    if not (title or summary):
        return False
    with _lock:
        c = _db()
        if src != "user" and title:
            c.execute("UPDATE conversations SET title=?, title_src='auto' WHERE id=?", (title, conv_id))
        c.execute("UPDATE conversations SET summary=?, topics=?, digest_count=? WHERE id=?",
                  (summary, topics_s, count, conv_id))
        c.commit()
    return True


def _work() -> None:
    while True:
        try:
            cid = _jobs.get(timeout=30)
        except queue.Empty:
            return
        try:
            digest_now(cid)
        except Exception as e:                       # never let a bad reply kill the worker
            print(f"[ChatStore] digest failed for chat {cid}: {e}")
        finally:
            with _lock:
                _queued.discard(cid)
        time.sleep(_JOB_GAP)


# ── reading (the panel and the tool both use these) ─────────────────────────

def _row_to_dict(r: sqlite3.Row) -> dict:
    return {k: r[k] for k in r.keys()}


def list_conversations(limit: int = 500, days_ago: int | None = None) -> list[dict]:
    """Pinned first, then newest activity first."""
    with _lock:
        sql = "SELECT * FROM conversations WHERE msg_count > 0"
        args: list = []
        if days_ago:
            sql += " AND updated >= ?"
            args.append(time.time() - days_ago * 86400)
        sql += " ORDER BY pinned DESC, updated DESC LIMIT ?"
        args.append(limit)
        return [_row_to_dict(r) for r in _db().execute(sql, args).fetchall()]


def get_conversation(conv_id: int) -> dict | None:
    with _lock:
        c = _db()
        row = c.execute("SELECT * FROM conversations WHERE id=?", (conv_id,)).fetchone()
        if row is None:
            return None
        d = _row_to_dict(row)
        d["messages"] = [_row_to_dict(m) for m in c.execute(
            "SELECT id, ts, role, text FROM messages WHERE conv_id=? ORDER BY id", (conv_id,)).fetchall()]
        return d


def stats() -> dict:
    with _lock:
        c = _db()
        n = c.execute("SELECT COUNT(*) FROM conversations WHERE msg_count>0").fetchone()[0]
        m = c.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        first = c.execute("SELECT MIN(created) FROM conversations WHERE msg_count>0").fetchone()[0]
        return {"chats": int(n), "messages": int(m), "first": first}


def search_messages(query: str, limit: int = 12, days_ago: int | None = None) -> list[dict]:
    """Best message-level matches: [{conv_id, title, ts, role, snippet}, ...]."""
    toks = _tokens(query)
    if not toks:
        return []
    since = time.time() - days_ago * 86400 if days_ago else 0.0
    with _lock:
        c = _db()
        rows: list[sqlite3.Row] = []
        use_fts = HAS_FTS and not _needs_like(toks)
        if use_fts:
            for mode in ("and", "or"):
                try:
                    rows = c.execute(
                        "SELECT m.id, m.conv_id, m.ts, m.role, m.text, "
                        "snippet(msg_fts, 0, '«', '»', '…', 14) AS snip, c.title "
                        "FROM msg_fts JOIN messages m ON m.id = msg_fts.rowid "
                        "JOIN conversations c ON c.id = m.conv_id "
                        "WHERE msg_fts MATCH ? AND m.ts >= ? ORDER BY bm25(msg_fts), m.ts DESC LIMIT ?",
                        (_fts_query(toks, mode), since, limit)).fetchall()
                except sqlite3.OperationalError:
                    rows = []
                if rows or len(toks) == 1:
                    break
        else:
            like = " AND ".join(["m.text LIKE ?"] * len(toks))
            rows = c.execute(
                "SELECT m.id, m.conv_id, m.ts, m.role, m.text, m.text AS snip, c.title "
                "FROM messages m JOIN conversations c ON c.id = m.conv_id "
                f"WHERE {like} AND m.ts >= ? ORDER BY m.ts DESC LIMIT ?",
                [f"%{t}%" for t in toks] + [since, limit]).fetchall()
        out = []
        for r in rows:
            snip = r["snip"] if use_fts else _manual_snippet(r["text"], toks)
            out.append({"conv_id": int(r["conv_id"]), "title": r["title"], "ts": float(r["ts"]),
                        "role": r["role"], "snippet": snip, "msg_id": int(r["id"])})
        return out


def _manual_snippet(text: str, toks: list[str], width: int = 120) -> str:
    low = text.lower()
    pos = min([low.find(t) for t in toks if low.find(t) >= 0] or [0])
    a = max(0, pos - width // 3)
    return ("…" if a else "") + text[a:a + width] + ("…" if a + width < len(text) else "")


def search_conversations(query: str, limit: int = 50) -> list[dict]:
    """Chats matching by title/summary/topics OR by anything said inside them.
    Each result is a chat dict plus 'snippet' (the best matching text)."""
    toks = _tokens(query)
    if not toks:
        return list_conversations(limit)
    found: dict[int, dict] = {}
    with _lock:
        c = _db()
        ids: list[int] = []
        if HAS_FTS and not _needs_like(toks):
            for mode in ("and", "or"):
                try:
                    r = c.execute("SELECT rowid FROM conv_fts WHERE conv_fts MATCH ? "
                                  "ORDER BY bm25(conv_fts) LIMIT ?",
                                  (_fts_query(toks, mode), limit)).fetchall()
                except sqlite3.OperationalError:
                    r = []
                ids = [int(x[0]) for x in r]
                if ids or len(toks) == 1:
                    break
        else:
            like = " AND ".join(["(title LIKE ? OR summary LIKE ? OR topics LIKE ?)"] * len(toks))
            args = []
            for t in toks:
                args += [f"%{t}%"] * 3
            ids = [int(x[0]) for x in c.execute(f"SELECT id FROM conversations WHERE {like} LIMIT ?",
                                                args + [limit]).fetchall()]
        for i in ids:
            row = c.execute("SELECT * FROM conversations WHERE id=? AND msg_count>0", (i,)).fetchone()
            if row is not None:
                d = _row_to_dict(row)
                d["snippet"] = d.get("summary") or ""
                found[i] = d
    for h in search_messages(query, limit=limit * 2):
        if h["conv_id"] not in found:
            conv = None
            with _lock:
                r = _db().execute("SELECT * FROM conversations WHERE id=?", (h["conv_id"],)).fetchone()
                conv = _row_to_dict(r) if r is not None else None
            if conv is None:
                continue
            conv["snippet"] = h["snippet"]
            found[h["conv_id"]] = conv
    res = list(found.values())
    res.sort(key=lambda d: (-int(d.get("pinned") or 0), -float(d["updated"])))
    return res[:limit]


# ── for the assistant ───────────────────────────────────────────────────────

def _find_conv(ref: str) -> dict | None:
    ref = (ref or "").strip().lstrip("#")
    if not ref:
        return None
    with _lock:
        c = _db()
        if ref.isdigit():
            r = c.execute("SELECT * FROM conversations WHERE id=?", (int(ref),)).fetchone()
            if r is not None:
                return _row_to_dict(r)
        like = f"%{ref}%"
        r = c.execute("SELECT * FROM conversations WHERE (title LIKE ? OR topics LIKE ? OR summary LIKE ?) "
                      "AND msg_count>0 ORDER BY updated DESC LIMIT 1", (like, like, like)).fetchone()
        if r is not None:
            return _row_to_dict(r)
    hits = search_conversations(ref, limit=1)
    return hits[0] if hits else None


def _one_line(s: str, n: int) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def recall_for_assistant(action: str = "search", query: str = "", conversation: str = "",
                         days_ago: int | None = None, limit: int = 10) -> str:
    """The `recall_chats` tool. Always returns plain text for the model to read."""
    try:
        return _recall(action, query, conversation, days_ago, limit)
    except Exception as e:
        return f"The chat archive could not be read: {e}"


def _recall(action, query, conversation, days_ago, limit) -> str:
    action = (action or "search").strip().lower()
    st = stats()
    if st["messages"] == 0:
        return "The chat archive is empty: nothing has been saved yet."
    try:
        days_ago = int(days_ago) if days_ago else None
    except (TypeError, ValueError):
        days_ago = None

    if action == "open":
        conv = _find_conv(conversation or query)
        if conv is None:
            return f"No saved chat matches '{conversation or query}'. Try action='list' or action='search'."
        full = get_conversation(int(conv["id"]))
        lines = [f"CHAT #{full['id']} — \"{full['title']}\" — {_fmt_dt(full['created'])} "
                 f"to {_fmt_dt(full['updated'])} — {full['msg_count']} messages"]
        if full["summary"]:
            lines.append(f"Summary: {full['summary']}")
        msgs = full["messages"]
        budget, shown = 6500, []
        for m in msgs:
            who = "USER" if m["role"] == "user" else "ASSISTANT"
            shown.append(f"[{datetime.fromtimestamp(m['ts']).strftime('%H:%M')}] {who}: {m['text'][:700]}")
        body = "\n".join(shown)
        if len(body) > budget:
            head, tail = [], []
            used = 0
            for s in shown[:6]:
                head.append(s)
                used += len(s)
            for s in reversed(shown[6:]):
                if used + len(s) > budget:
                    break
                tail.append(s)
                used += len(s)
            tail.reverse()
            skipped = len(shown) - len(head) - len(tail)
            body = "\n".join(head + [f"… ({skipped} messages in the middle left out — "
                                     "search with keywords to find them) …"] + tail)
        lines.append(body)
        return "\n".join(lines)

    if action == "list":
        rows = list_conversations(limit=max(5, min(int(limit or 10), 30)), days_ago=days_ago)
        if query:
            rows = search_conversations(query, limit=max(5, min(int(limit or 10), 30)))
        if not rows:
            return "No saved chats match that."
        out = [f"{st['chats']} chats saved in total ({st['messages']} messages). Showing {len(rows)}:"]
        for r in rows:
            out.append(f"#{r['id']} | {_fmt_dt(r['updated'])} | \"{r['title']}\" | {r['msg_count']} msgs"
                       + (f" | {_one_line(r['summary'], 160)}" if r["summary"] else ""))
        return "\n".join(out)

    # search (default)
    if not query.strip():
        return "Give me keywords to search for (a name, an app, a topic), or use action='list'."
    hits = search_messages(query, limit=max(5, min(int(limit or 10), 20)), days_ago=days_ago)
    chats = search_conversations(query, limit=6)
    if not hits and not chats:
        return f"Nothing in the saved chats matches '{query}'."
    out = []
    if hits:
        out.append(f"Messages matching '{query}' (best first):")
        for h in hits:
            who = "USER" if h["role"] == "user" else "ASSISTANT"
            out.append(f"- chat #{h['conv_id']} \"{_one_line(h['title'], 50)}\" | {_fmt_dt(h['ts'])} | "
                       f"{who}: {_one_line(h['snippet'], 220)}")
    if chats:
        out.append("Chats about it:")
        for r in chats:
            out.append(f"- #{r['id']} \"{_one_line(r['title'], 50)}\" | {_fmt_dt(r['updated'])}"
                       + (f" | {_one_line(r['summary'], 150)}" if r["summary"] else ""))
    out.append("Use action='open' with a chat number to read one in full.")
    return "\n".join(out)


def prompt_block(n_recent: int = 6, max_chars: int = 1500) -> str:
    """A short index of recent chats for the system prompt of a new session."""
    try:
        st = stats()
        if st["messages"] == 0:
            return ("[PAST CHATS]\nEvery conversation you have with this user is saved word for word. "
                    "Nothing is saved yet. When they later ask what was said earlier, call recall_chats.\n")
        rows = list_conversations(limit=n_recent + 1)
        rows = [r for r in rows if r["msg_count"] >= 2][:n_recent]
        lines = [
            "[PAST CHATS]",
            f"You keep every conversation with this user, word for word, in a searchable archive: "
            f"{st['chats']} chats, {st['messages']} messages, since {_fmt_dt(st['first'], False)}. "
            "You cannot see them all at once, but you CAN look anything up.",
        ]
        if rows:
            lines.append("Most recent chats (newest first):")
            for r in rows:
                s = f"- #{r['id']} {_fmt_dt(r['updated'], False)} — {_one_line(r['title'], 50)}"
                if r["summary"]:
                    s += f": {_one_line(r['summary'], 130)}"
                lines.append(s)
        lines.append(
            "RULE: whenever the user asks what they said, asked, decided or were told earlier — 'last time', "
            "'yesterday', 'which chat', 'what was my question about X', 'continue where we stopped' — call "
            "recall_chats FIRST (action='search' with keywords, 'list' for recent ones, 'open' to read one chat "
            "in full). Never say you don't remember a past conversation without checking. Report what was "
            "actually said, with the date; if the archive has nothing, say so plainly.")
        text = "\n".join(lines) + "\n"
        return text if len(text) <= max_chars else text[: max_chars - 1] + "…\n"
    except Exception as e:                      # the prompt must never fail because of the archive
        print(f"[ChatStore] prompt block failed: {e}")
        return ""
