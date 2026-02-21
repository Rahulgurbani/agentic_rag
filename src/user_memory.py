import json
import os
from copy import deepcopy

DEFAULT_PREFERENCES = {
    "preferred_domain": None,
    "detail_level": "medium",     
    "answer_style": "neutral"     
}

MEMORY_DIR = "memory"
PREF_FILE = os.path.join(MEMORY_DIR, "user_preferences.json")


def _ensure_store():
    os.makedirs(MEMORY_DIR, exist_ok=True)
    if not os.path.exists(PREF_FILE):
        with open(PREF_FILE, "w") as f:
            json.dump({}, f)


def load_preferences(session_id: str) -> dict:
    _ensure_store()

    with open(PREF_FILE, "r") as f:
        data = json.load(f)

    prefs = deepcopy(DEFAULT_PREFERENCES)
    prefs.update(data.get(session_id, {}))
    return prefs


def save_preferences(session_id: str, prefs: dict):
    _ensure_store()

    with open(PREF_FILE, "r") as f:
        data = json.load(f)

    data[session_id] = prefs

    with open(PREF_FILE, "w") as f:
        json.dump(data, f, indent=2)
