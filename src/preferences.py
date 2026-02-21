import json
import os

PREF_PATH = "user_preferences.json"



def load_all():
    if not os.path.exists(PREF_PATH):
        return {}
    with open(PREF_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_all(data):
    with open(PREF_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def default_preferences():
    return {
        
        "preferred_domains": {},

        
        "detail_level": "medium",     # short | medium | long
        "answer_style": "neutral",    # neutral | technical | simple
        "format": "paragraph",        # paragraph | bullets


        "signals": {
            "short": 0,
            "long": 0,
            "technical": 0,
            "simple": 0,
        },

        # Usage stats
        "stats": {
            "queries": 0
        }
    }



def load_preferences(session_id: str):
    data = load_all()
    prefs = data.get(session_id)

    if not prefs:
        prefs = default_preferences()

    # Forward-compatible schema safety
    defaults = default_preferences()
    for k, v in defaults.items():
        if k not in prefs:
            prefs[k] = v
        elif isinstance(v, dict):
            for sk, sv in v.items():
                if sk not in prefs[k]:
                    prefs[k][sk] = sv

    return prefs



def update_preferences(
    session_id: str,
    query: str,
    domains: list[str] | None = None
):
    """
    Preference learning rules:
    - Explicit instructions apply once (DO NOT persist)
    - Preferences update only via repeated behavior
    - Defaults remain stable unless reinforced
    """

    data = load_all()
    prefs = load_preferences(session_id)

    q = query.lower().strip()
    words = q.split()

    signals = prefs["signals"]

    # ---------------------------------------------
    # 1️⃣ Domain affinity (soft decay)
    # ---------------------------------------------
    if domains:
        for d in domains:
            prev = prefs["preferred_domains"].get(d, 0.0)
            prefs["preferred_domains"][d] = prev * 0.9 + 0.1

    # ---------------------------------------------
    # 2️⃣ Detail level learning (IMPORTANT)
    # ---------------------------------------------
    explicit_short = any(w in q for w in ["short", "brief", "one line"])
    explicit_long = any(w in q for w in ["explain in detail", "detailed", "deep"])

    # Explicit requests → do NOT persist
    if not explicit_short and not explicit_long:
        if len(words) <= 4:
            signals["short"] += 1
        elif len(words) >= 10:
            signals["long"] += 1

    # Promote preference only after repetition
    if signals["short"] >= 3:
        prefs["detail_level"] = "short"
    elif signals["long"] >= 3:
        prefs["detail_level"] = "long"
    else:
        prefs["detail_level"] = "medium"

    # ---------------------------------------------
    # 3️⃣ Answer style learning
    # ---------------------------------------------
    if any(w in q for w in ["formula", "equation", "algorithm", "complexity"]):
        signals["technical"] += 1
    elif any(w in q for w in ["simple", "easy", "beginner"]):
        signals["simple"] += 1

    if signals["technical"] >= 3:
        prefs["answer_style"] = "technical"
    elif signals["simple"] >= 3:
        prefs["answer_style"] = "simple"
    else:
        prefs["answer_style"] = "neutral"



    
    if any(w in q for w in ["list", "points", "steps", "bullet"]):
        prefs["format"] = "bullets"

    
    prefs["stats"]["queries"] += 1

    data[session_id] = prefs
    save_all(data)

    return prefs
