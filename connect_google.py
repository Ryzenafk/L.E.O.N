"""
connect_google.py — one-time Google login for the morning briefing.

Run it ONCE, from the project folder (the one with main.py), with your venv:

    python connect_google.py            log in + test
    python connect_google.py --test     only test the saved login
    python connect_google.py --reset    forget the saved login

It opens your browser, you pick your Google account and press Allow.
Permissions asked: READ-ONLY Gmail and READ-ONLY Calendar.
"""
import glob
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from core import google_workspace as gw  # noqa: E402


def _find_secret() -> Path | None:
    if gw.SECRET_FILE.exists():
        return gw.SECRET_FILE
    for pat in (str(HERE / "client_secret*.json"),
                str(gw.GOOGLE_DIR / "client_secret*.json"),
                str(Path.home() / "Downloads" / "client_secret*.json")):
        hits = sorted(glob.glob(pat), key=lambda p: Path(p).stat().st_mtime, reverse=True)
        if hits:
            return Path(hits[0])
    return None


def _test() -> bool:
    print("\nTesting the connection...")
    r = gw.build_briefing()
    if not r["ok"]:
        print("FAILED:", r["error"])
        return False
    print("\n" + r["display"])
    if r["error"]:
        print("\nPartly worked:", r["error"])
    return True


def main() -> int:
    if "--reset" in sys.argv:
        gw.TOKEN_FILE.unlink(missing_ok=True)
        print("Saved Google login removed.")
        return 0

    if not gw.libs_installed():
        print("Google libraries are missing. Run this, then run me again:\n\n"
              "    pip install google-api-python-client google-auth-oauthlib\n")
        return 1

    if "--test" in sys.argv:
        return 0 if _test() else 1

    secret = _find_secret()
    if not secret:
        print("client_secret.json not found.\n"
              f"Put the file Google gave you here:\n    {gw.SECRET_FILE}\n"
              "(any name like client_secret_123.json is fine in the project folder "
              "or Downloads)")
        return 1

    if secret != gw.SECRET_FILE:
        gw.GOOGLE_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(secret, gw.SECRET_FILE)
        print(f"Copied {secret.name} -> {gw.SECRET_FILE}")

    print("Browser khulega. Apna Google account chuno aur Allow dabao...")
    try:
        gw.authorize(gw.SECRET_FILE)
    except Exception as e:
        print(f"\nLogin failed: {type(e).__name__}: {e}")
        print("Common cause: your Gmail is not added under 'Test users' on the OAuth "
              "consent screen. Add it there and run me again.")
        return 1

    print("Login saved.")
    return 0 if _test() else 1


if __name__ == "__main__":
    sys.exit(main())
