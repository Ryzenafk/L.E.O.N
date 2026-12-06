"""
Voice access to Gmail + Calendar (read-only).

    "kal ke emails batao"          -> what=emails, days_back=1
    "aaj ka calendar kya hai"      -> what=calendar
    "kal meri kya meetings hain"   -> what=calendar, days_ahead=1
"""
from core import google_workspace as gw

PLUGIN = {
    "name": "google_briefing",
    "description": (
        "Read the user's Gmail inbox and Google Calendar (read-only). Use for "
        "'what emails did I get yesterday', 'any important mail', 'what is on my "
        "calendar today/tomorrow', 'do I have meetings'. what = emails | calendar "
        "| both. days_back: 1 = yesterday's emails, 0 = today's. days_ahead: 0 = "
        "today's calendar, 1 = tomorrow. Do NOT use for sending mail or creating "
        "events — this tool can only read."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "what":       {"type": "STRING",  "description": "emails, calendar or both"},
            "days_back":  {"type": "INTEGER", "description": "emails: 1=yesterday, 0=today, 2=day before"},
            "days_ahead": {"type": "INTEGER", "description": "calendar: 0=today, 1=tomorrow"},
        },
        "required": [],
    },
}


def run(parameters: dict, player=None, session_memory=None) -> str:
    try:
        text = gw.answer(
            parameters.get("what", "both"),
            int(parameters.get("days_back", 1) or 0) if "days_back" in parameters else 1,
            int(parameters.get("days_ahead", 0) or 0),
        )
    except Exception as e:
        return f"Sir, the Google briefing failed: {e}"
    if player:
        try:
            player.write_log("JARVIS: checked Gmail / Calendar")
        except Exception:
            pass
    return text
