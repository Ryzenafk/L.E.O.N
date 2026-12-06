"""
make_green_black.py - take the green out of the HUD, without losing the details.

Plain "everything black" makes text, rings and buttons vanish on a dark HUD, so
this recolours by ROLE instead:

    bright greens (text, arcs, bars)   ->  the accent colour   (default silver #d9d9d9)
    medium greens (borders, dim text)  ->  a dimmer accent
    dark green button fills            ->  near-black (#0a0a0a ... #181818)
                                           (hover fills stay a touch lighter than
                                            the resting fill, so hover still shows)

Usage (run from inside the project folder, venv active, app closed):

    python make_green_black.py ui.py
    python make_green_black.py ui.py dashboard/static/app.html        # phone page too
    python make_green_black.py --accent "#ff3355" ui.py               # red instead of silver
    python make_green_black.py --accent "#ffffff" ui.py               # white
    python make_green_black.py --black ui.py                          # EVERYTHING pure black

If you already ran an earlier version of this script, add --restore so the file
is first rebuilt from its <name>.bak_green backup (note: any edits you made to
the file AFTER that earlier run are lost, so do it before editing again):

    python make_green_black.py --restore ui.py

Colours with transparency keep it (#8000ff88 -> #80d9d9d9, rgba(...,0.4) stays 0.4).
A backup <name>.bak_green is saved before the first change. --check only lists
what is still green and changes nothing.
"""

from __future__ import annotations

import colorsys
import re
import shutil
import sys
from pathlib import Path

HEX = re.compile(r"#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3})(?![0-9a-zA-Z])")
FUNC = re.compile(r"\b(QColor|rgba?)\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})")
NAME = re.compile(r"(?<![\w.#-])(green|lime|limegreen|darkgreen|springgreen)(?![\w-])")


ACCENT = (217, 217, 217)        # set by --accent
PURE_BLACK = False              # set by --black


def is_green(r: int, g: int, b: int) -> bool:
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    return 75.0 <= h * 360.0 <= 170.0 and s > 0.30 and v > 0.04


def target_rgb(r: int, g: int, b: int):
    """Pick the replacement for one green colour, by how bright it was."""
    if PURE_BLACK:
        return (0, 0, 0)
    v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)[2]
    if v >= 0.85:                                   # bright: text, arcs, bars
        return ACCENT
    if v >= 0.45:                                   # medium: borders, dim text
        return tuple(int(c * 0.55) for c in ACCENT)
    if v >= 0.115:                                  # hover fills
        return (24, 24, 24)
    if v >= 0.09:                                   # resting button fills
        return (16, 16, 16)
    return (10, 10, 10)                             # the darkest fills


def to_hex(rgb) -> str:
    return "#%02x%02x%02x" % rgb


def fix_text(text: str, web: bool):
    """Return (new_text, [(line_no, old, new), ...])."""
    changes = []
    out_lines = []
    for ln, line in enumerate(text.split("\n"), 1):

        def hex_sub(m):
            raw = m.group(0)
            t = raw[1:]
            if len(t) == 3:
                t = "".join(c * 2 for c in t)
            alpha = t[:2] if len(t) == 8 else ""
            rgb = t[2:] if len(t) == 8 else t
            r, g, b = int(rgb[0:2], 16), int(rgb[2:4], 16), int(rgb[4:6], 16)
            if not is_green(r, g, b):
                return raw
            new = "#" + alpha + to_hex(target_rgb(r, g, b))[1:]
            changes.append((ln, raw, new))
            return new

        def func_sub(m):
            r, g, b = int(m.group(2)), int(m.group(3)), int(m.group(4))
            if not is_green(r, g, b):
                return m.group(0)
            tr, tg, tb = target_rgb(r, g, b)
            new = f"{m.group(1)}({tr},{tg},{tb}"
            changes.append((ln, m.group(0), new))
            return new

        def name_sub(m):
            new = "#000000" if PURE_BLACK else to_hex(ACCENT)
            changes.append((ln, m.group(0), new))
            return new

        line = HEX.sub(hex_sub, line)
        line = FUNC.sub(func_sub, line)
        if web:
            line = NAME.sub(name_sub, line)
        out_lines.append(line)
    return "\n".join(out_lines), changes


def main(argv) -> int:
    global ACCENT, PURE_BLACK
    args = list(argv)
    check = "--check" in args
    restore = "--restore" in args
    if "--black" in args:
        PURE_BLACK = True
    if "--accent" in args:
        i = args.index("--accent")
        try:
            hx = args[i + 1].lstrip("#")
            if len(hx) == 3:
                hx = "".join(c * 2 for c in hx)
            ACCENT = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
        except Exception:
            print("!! --accent needs a colour like  --accent \"#d9d9d9\"")
            return 1
        del args[i:i + 2]
    files = [a for a in args if not a.startswith("--")]
    if not files:
        print(__doc__)
        return 1
    total = 0
    for name in files:
        path = Path(name)
        if not path.is_file():
            print(f"!! not found: {name}")
            continue
        bak = Path(str(path) + ".bak_green")
        if restore and bak.is_file() and not check:
            shutil.copyfile(bak, path)
            print(f"{name}: restored from {bak.name}")
        raw = path.read_bytes()
        crlf = b"\r\n" in raw
        text = raw.decode("utf-8")
        text = text.replace("\r\n", "\n")
        web = path.suffix.lower() in (".html", ".css", ".js")
        new_text, changes = fix_text(text, web)
        total += len(changes)
        print(f"{name}: {len(changes)} green colour(s) {'found' if check else 'changed'}")
        for ln, old, new in changes:
            print(f"    line {ln:>5}: {old}  ->  {new}")
        if check or not changes:
            continue
        if not bak.is_file():
            shutil.copyfile(path, bak)
        if crlf:
            new_text = new_text.replace("\n", "\r\n")
        path.write_bytes(new_text.encode("utf-8"))
    print(f"\nDone. {total} colour(s) {'still green' if check else 'recoloured'}.")
    if not check and total:
        print("Backups saved as <file>.bak_green - restart the app to see the result.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
