"""
install_chat_history.py - adds the permanent chat archive + CHAT HISTORY panel.

Put these THREE files in the project folder (the one that holds main.py and ui.py):

    install_chat_history.py   (this file)
    chat_store.py             (the database / search / titles / assistant tool)
    chat_history_ui.py        (the sidebar panel)

Then, with the app closed and the venv active:

    python install_chat_history.py            install
    python install_chat_history.py --check    show what would change, change nothing
    python install_chat_history.py --uninstall   put main.py / ui.py back as they were

What it does
------------
  * copies chat_store.py     -> memory/chat_store.py
  * copies chat_history_ui.py -> core/chat_history_ui.py
  * main.py : imports the archive, gives the assistant a `recall_chats` tool,
              and adds a "[PAST CHATS]" index of your recent chats to its prompt
  * ui.py   : saves every spoken and typed message as it is logged, and adds a
              💬 button to the header that opens the chat history panel

Safety
------
Every edit is anchored on exact existing code. If an anchor is missing or
appears more than once, NOTHING is changed and it tells you which one. The
patched files are compiled before they replace the originals, the first-ever
copy of each is kept as <name>.bak_chat, and running the installer twice is
harmless. Your chats are stored in memory/chats.db and are never touched by
--uninstall.
"""

from __future__ import annotations

import py_compile
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARK = "[chat-history]"


# ── what gets inserted ──────────────────────────────────────────────────────

MAIN_IMPORT = f"from memory import chat_store  # {MARK}\n"

MAIN_TOOL_DECL = f'''    {{  # {MARK}
        "name": "recall_chats",
        "description": (
            "Search or open the user's SAVED PAST CONVERSATIONS. Every chat with the user "
            "is stored word for word, with its date, time and a topic title. "
            "Call this FIRST whenever the user asks what they said, asked, decided or were told "
            "earlier: 'last time', 'yesterday', 'which chat was X in', 'what was my question about "
            "Y', 'did I ever ask you about Z', 'continue where we stopped'. "
            "Never say you do not remember a past conversation without calling this. "
            "action='search' finds messages by keywords (names, apps, topics, words the user used); "
            "action='list' lists recent chats (use days_ago to limit); "
            "action='open' reads one chat in full by its number or part of its title. "
            "It is a local database: instant and free. Report what was actually said, with the date."
        ),
        "parameters": {{
            "type": "OBJECT",
            "properties": {{
                "action": {{
                    "type": "STRING",
                    "description": "search (default) | list | open",
                }},
                "query": {{
                    "type": "STRING",
                    "description": "Keywords to look for, e.g. 'snapchat', 'sql practical', 'ultron face'.",
                }},
                "conversation": {{
                    "type": "STRING",
                    "description": "For action='open': the chat number (e.g. 12) or part of its title.",
                }},
                "days_ago": {{
                    "type": "INTEGER",
                    "description": "Only consider chats from the last N days (1 = today and yesterday).",
                }},
            }},
            "required": [],
        }},
    }},
'''

MAIN_DISPATCH = f'''            elif name == "recall_chats":  # {MARK}
                # Local archive search: no network, no second model.
                result = chat_store.recall_for_assistant(
                    action=str(args.get("action", "search") or "search"),
                    query=str(args.get("query", "") or ""),
                    conversation=str(args.get("conversation", "") or ""),
                    days_ago=args.get("days_ago"),
                )

'''

MAIN_PROMPT = f'''        try:  # {MARK}
            chat_store.catch_up()                  # title/summary for any older chat that lacks one
            _chat_blk = chat_store.prompt_block()  # short index of the most recent chats
            if _chat_blk:
                parts.append(_chat_blk)
        except Exception as _e:
            print(f"[ChatStore] prompt block skipped: {{_e}}")
'''

UI_WRITE_LOG = f'''        try:  # {MARK}
            from memory import chat_store as _cs
            _cs.record_log_line(text, getattr(self._win, "_assistant_name", "JARVIS"))
        except Exception:
            pass
'''

UI_TYPED = f'''        try:  # {MARK}
            from memory import chat_store as _cs
            _cs.record("user", txt)
        except Exception:
            pass
'''

UI_BUTTON = f'''        # {MARK} header button: opens the saved-chats panel
        self._chat_btn = QPushButton("💬")
        self._chat_btn.setFixedSize(26, 26)
        self._chat_btn.setFont(QFont("Courier New", 11))
        self._chat_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._chat_btn.setToolTip("Chat history — every conversation, searchable")
        self._chat_btn.setStyleSheet(self._drawer_btn.styleSheet())
        self._chat_btn.clicked.connect(self._open_chat_history)
        lay.addSpacing(4)
        lay.addWidget(self._chat_btn)
'''

UI_METHOD = f'''    def _open_chat_history(self):  # {MARK}
        try:
            from core.chat_history_ui import open_chat_history
            open_chat_history(self)
        except Exception as e:
            self._log.append_log(f"ERR: Chat history failed — {{e}}")

'''


# ── patch machinery ─────────────────────────────────────────────────────────

class PatchError(Exception):
    pass


def _once(text: str, anchor: str, what: str) -> int:
    n = text.count(anchor)
    if n != 1:
        raise PatchError(f"{what}: expected the anchor exactly once, found {n} time(s):\n"
                         f"      {anchor.strip()[:90]!r}")
    return text.index(anchor)


def patch_main(t: str) -> tuple[str, list[str]]:
    done = []
    if f"# {MARK}" in t and "recall_chats" in t:
        return t, ["main.py already patched - skipped"]
    # 1. import
    m = re.search(r"from memory\.memory_manager import \(\n(?:.*\n)*?\)\n", t)
    if not m:
        raise PatchError("main.py import: the 'from memory.memory_manager import (...)' block was not found")
    t = t[:m.end()] + MAIN_IMPORT + t[m.end():]
    done.append("main.py: imported chat_store")
    # 2. tool declaration (before the 'undo' tool)
    anchor = '    {\n        "name": "undo",\n'
    i = _once(t, anchor, "main.py tool list")
    t = t[:i] + MAIN_TOOL_DECL + t[i:]
    done.append("main.py: added the recall_chats tool")
    # 3. dispatch
    anchor = '            elif name == "undo":\n'
    i = _once(t, anchor, "main.py tool dispatch")
    t = t[:i] + MAIN_DISPATCH + t[i:]
    done.append("main.py: tool calls are answered from the archive")
    # 4. prompt
    anchor = "        if mem_str:\n            parts.append(mem_str)\n"
    i = _once(t, anchor, "main.py system prompt")
    t = t[:i + len(anchor)] + MAIN_PROMPT + t[i + len(anchor):]
    done.append("main.py: recent-chats index added to every session's prompt")
    return t, done


def patch_ui(t: str) -> tuple[str, list[str]]:
    done = []
    if f"# {MARK}" in t and "_open_chat_history" in t:
        return t, ["ui.py already patched - skipped"]
    # 1. spoken lines + assistant replies: the log funnel
    d = _once(t, "    def write_log(self, text: str):\n", "ui.py write_log")
    e = t.find("        self._win._log_sig.emit(text)\n", d)
    if e < 0 or e - d > 900:
        raise PatchError("ui.py write_log: the line 'self._win._log_sig.emit(text)' was not found inside write_log")
    t = t[:e] + UI_WRITE_LOG + t[e:]
    done.append("ui.py: every spoken line and reply is saved as it is logged")
    # 2. typed messages
    anchor = '        self._log.append_log(f"You: {txt}")\n'
    i = _once(t, anchor, "ui.py typed messages")
    t = t[:i + len(anchor)] + UI_TYPED + t[i + len(anchor):]
    done.append("ui.py: typed messages are saved too")
    # 3. header button
    anchor = "        lay.addWidget(self._ctrl_btn)\n"
    i = _once(t, anchor, "ui.py header")
    t = t[:i + len(anchor)] + UI_BUTTON + t[i + len(anchor):]
    done.append("ui.py: 💬 button added to the header")
    # 4. opener
    anchor = "    def _open_memory_panel(self):\n"
    i = _once(t, anchor, "ui.py panel opener")
    t = t[:i] + UI_METHOD + t[i:]
    done.append("ui.py: panel opener added")
    return t, done


def read(path: Path) -> tuple[str, bool]:
    raw = path.read_bytes()
    crlf = b"\r\n" in raw
    return raw.decode("utf-8").replace("\r\n", "\n"), crlf


def write(path: Path, text: str, crlf: bool) -> None:
    if crlf:
        text = text.replace("\n", "\r\n")
    path.write_bytes(text.encode("utf-8"))


def compiles(text: str, crlf: bool) -> str | None:
    """None if the code compiles, else the error message."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "check.py"
        write(p, text, crlf)
        try:
            py_compile.compile(str(p), doraise=True)
        except py_compile.PyCompileError as e:
            return str(e)
    return None


def main(argv) -> int:
    check = "--check" in argv
    uninstall = "--uninstall" in argv
    root = Path.cwd()
    main_py, ui_py = root / "main.py", root / "ui.py"
    mem_dir, core_dir = root / "memory", root / "core"

    for p in (main_py, ui_py):
        if not p.is_file():
            print(f"!! {p.name} not found in {root}\n   Run this from the folder that contains main.py and ui.py.")
            return 1
    if not mem_dir.is_dir() or not core_dir.is_dir():
        print("!! memory/ or core/ folder missing - wrong folder?")
        return 1

    if uninstall:
        for p in (main_py, ui_py):
            bak = Path(str(p) + ".bak_chat")
            if bak.is_file():
                shutil.copyfile(bak, p)
                print(f"restored {p.name} from {bak.name}")
            else:
                print(f"no backup for {p.name} - nothing to restore")
        print("Done. Your saved chats (memory/chats.db) were left untouched.")
        return 0

    src_store, src_ui = HERE / "chat_store.py", HERE / "chat_history_ui.py"
    for s in (src_store, src_ui):
        if not s.is_file():
            print(f"!! {s.name} must be next to install_chat_history.py (looked in {HERE})")
            return 1

    plan, new_text = [], {}
    try:
        for path, fn in ((main_py, patch_main), (ui_py, patch_ui)):
            text, crlf = read(path)
            out, done = fn(text)
            err = compiles(out, crlf)
            if err:
                raise PatchError(f"{path.name} would not compile after patching:\n{err}")
            plan += done
            new_text[path] = (out, crlf, out != text)
    except PatchError as e:
        print(f"\n!! Nothing was changed.\n   {e}\n")
        print("   (This usually means main.py or ui.py was edited in the exact spot the installer\n"
              "    needs. Send me that message and I will adjust the patch.)")
        return 2

    print("Plan:")
    print("  - copy chat_store.py -> memory/chat_store.py")
    print("  - copy chat_history_ui.py -> core/chat_history_ui.py")
    for line in plan:
        print(f"  - {line}")
    if check:
        print("\n--check: nothing was changed.")
        return 0

    shutil.copyfile(src_store, mem_dir / "chat_store.py")
    shutil.copyfile(src_ui, core_dir / "chat_history_ui.py")
    for path, (out, crlf, changed) in new_text.items():
        if not changed:
            continue
        bak = Path(str(path) + ".bak_chat")
        if not bak.is_file():
            shutil.copyfile(path, bak)
        write(path, out, crlf)
    print("\nInstalled. Start the app: python main.py")
    print("Press the 💬 button in the header to open CHAT HISTORY.")
    print("Backups: main.py.bak_chat, ui.py.bak_chat   |   Undo: python install_chat_history.py --uninstall")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
