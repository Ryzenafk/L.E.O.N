"""
install_emotion.py - gives the assistant a mood, a bond with you, and a face that shows it.

Put these files in the project folder (the one that holds main.py and ui.py):

    install_emotion.py   (this file)
    emotion_core.py      (the emotion engine)
    dark_avatar.py       (updated: the face can now show moods)
    ultron_avatar.py     (updated: needs the new dark_avatar.py - include it if you use it)

Then, with the app closed and the venv active:

    python install_emotion.py              install
    python install_emotion.py --check      show what would change, change nothing
    python install_emotion.py --uninstall  put main.py / ui.py back (and the old avatar files)

What it does
------------
  * copies emotion_core.py -> memory/emotion_core.py
  * copies dark_avatar.py (and ultron_avatar.py if you gave it) -> core/
  * main.py : at every connect it tells the assistant its persona, its mood, how close
              you two are, how long you were away, and what was on your mind (an exam,
              a deadline...) - so tone and memory carry across sessions
  * ui.py   : every spoken or typed line and every task result is fed to the engine, which
              moves the mood; the avatar reads the mood and changes its face

Pick a personality any time (default "blend" = JARVIS's composure + Chitti's spark):

    python memory/emotion_core.py --persona jarvis      calm, dry wit
    python memory/emotion_core.py --persona chitti      curious, expressive
    python memory/emotion_core.py --persona blend
    python memory/emotion_core.py --status              what it feels right now

Safety: every edit is anchored on exact existing code (nothing changes if an anchor is
missing), the result is compiled before it replaces your file, the first copy of every
file is kept as <name>.bak_emotion, and running it twice is harmless. Works with or
without the chat-history installer. Your emotion state lives in memory/emotion_state.json
and is not touched by --uninstall.
"""

from __future__ import annotations

import py_compile
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARK = "[emotion]"

MAIN_IMPORT_ANCHOR_RE = r"from memory\.memory_manager import \(\n(?:.*\n)*?\)\n"
MAIN_IMPORT = f"from memory import emotion_core  # {MARK}\n"

MAIN_PROMPT = f'''        try:  # {MARK}
            emotion_core.on_session_start()        # counts the session, notices how long you were away
            _emo_blk = emotion_core.prompt_block() # persona + mood + bond + what's on their mind
            if _emo_blk:
                parts.append(_emo_blk)
        except Exception as _e:
            print(f"[Emotion] prompt block skipped: {{_e}}")
'''

UI_WRITE_LOG = f'''        try:  # {MARK}
            from memory import emotion_core as _emo
            _emo.observe_log_line(text, getattr(self._win, "_assistant_name", "JARVIS"))
        except Exception:
            pass
'''

UI_TYPED = f'''        try:  # {MARK}
            from memory import emotion_core as _emo
            _emo.observe_user(txt)
        except Exception:
            pass
'''


class PatchError(Exception):
    pass


def _once(text: str, anchor: str, what: str) -> int:
    n = text.count(anchor)
    if n != 1:
        raise PatchError(f"{what}: expected the anchor exactly once, found {n} time(s):\n"
                         f"      {anchor.strip()[:90]!r}")
    return text.index(anchor)


def patch_main(t: str):
    import re
    if f"# {MARK}" in t and "emotion_core" in t:
        return t, ["main.py already patched - skipped"]
    m = re.search(MAIN_IMPORT_ANCHOR_RE, t)
    if not m:
        raise PatchError("main.py import: the 'from memory.memory_manager import (...)' block was not found")
    t = t[:m.end()] + MAIN_IMPORT + t[m.end():]
    anchor = "        if mem_str:\n            parts.append(mem_str)\n"
    i = _once(t, anchor, "main.py system prompt")
    t = t[:i + len(anchor)] + MAIN_PROMPT + t[i + len(anchor):]
    return t, ["main.py: persona, mood, bond and 'on their mind' added to every session's prompt"]


def patch_ui(t: str):
    if f"# {MARK}" in t and "emotion_core" in t:
        return t, ["ui.py already patched - skipped"]
    d = _once(t, "    def write_log(self, text: str):\n", "ui.py write_log")
    e = t.find("        self._win._log_sig.emit(text)\n", d)
    if e < 0 or e - d > 1800:
        raise PatchError("ui.py write_log: the line 'self._win._log_sig.emit(text)' was not found inside write_log")
    t = t[:e] + UI_WRITE_LOG + t[e:]
    anchor = '        self._log.append_log(f"You: {txt}")\n'
    i = _once(t, anchor, "ui.py typed messages")
    t = t[:i + len(anchor)] + UI_TYPED + t[i + len(anchor):]
    return t, ["ui.py: every spoken/typed line and task result is fed to the emotion engine"]


def read(path: Path):
    raw = path.read_bytes()
    return raw.decode("utf-8").replace("\r\n", "\n"), b"\r\n" in raw


def write(path: Path, text: str, crlf: bool) -> None:
    if crlf:
        text = text.replace("\n", "\r\n")
    path.write_bytes(text.encode("utf-8"))


def compiles(text: str, crlf: bool):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "check.py"
        write(p, text, crlf)
        try:
            py_compile.compile(str(p), doraise=True)
        except py_compile.PyCompileError as e:
            return str(e)
    return None


def main(argv) -> int:
    check, uninstall = "--check" in argv, "--uninstall" in argv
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

    avatar_files = [core_dir / "dark_avatar.py", core_dir / "ultron_avatar.py"]
    if uninstall:
        for p in (main_py, ui_py, *avatar_files):
            bak = Path(str(p) + ".bak_emotion")
            if bak.is_file():
                shutil.copyfile(bak, p)
                print(f"restored {p.name} from {bak.name}")
        print("Done. Your emotion state (memory/emotion_state.json) was left untouched.")
        return 0

    src_core = HERE / "emotion_core.py"
    src_dark = HERE / "dark_avatar.py"
    src_ultron = HERE / "ultron_avatar.py"
    for s in (src_core, src_dark):
        if not s.is_file():
            print(f"!! {s.name} must be next to install_emotion.py (looked in {HERE})")
            return 1
    if (core_dir / "ultron_avatar.py").is_file() and not src_ultron.is_file():
        print("!! You have core/ultron_avatar.py but ultron_avatar.py (the updated one) is not next to this\n"
              "   installer. The old one cannot work with the new dark_avatar.py - put it here and run again.")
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
        print("   (Send me that message and I will adjust the patch.)")
        return 2

    copies = [(src_core, mem_dir / "emotion_core.py"), (src_dark, core_dir / "dark_avatar.py")]
    if src_ultron.is_file():
        copies.append((src_ultron, core_dir / "ultron_avatar.py"))
    print("Plan:")
    for s, d in copies:
        print(f"  - copy {s.name} -> {d.relative_to(root)}")
    for line in plan:
        print(f"  - {line}")
    if check:
        print("\n--check: nothing was changed.")
        return 0

    for s, d in copies:
        bak = Path(str(d) + ".bak_emotion")
        if d.is_file() and not bak.is_file():
            shutil.copyfile(d, bak)
        shutil.copyfile(s, d)
    for path, (out, crlf, changed) in new_text.items():
        if not changed:
            continue
        bak = Path(str(path) + ".bak_emotion")
        if not bak.is_file():
            shutil.copyfile(path, bak)
        write(path, out, crlf)
    print("\nInstalled. Start the app: python main.py")
    print("See what it feels:   python memory/emotion_core.py --status")
    print("Change personality:  python memory/emotion_core.py --persona jarvis   (or chitti / blend)")
    print("Undo:                python install_emotion.py --uninstall")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
