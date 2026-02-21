import uuid
from src.database import ingest_document, clear_database, list_indexed_files
from src.graph import create_agent
from src.preferences import load_preferences, update_preferences
from src.domain_registry import get_all_domains

agent = create_agent()


def main():
    print("🚀 main() started")
    session_id = str(uuid.uuid4())

    last_domains = None
    last_intent = None   # ✅ SINGLE SOURCE OF TRUTH

    print("\nAGENTIC DYNAMIC RAG SYSTEM")
    print(f"Session: {session_id}")

    print("\n📌 Discovered Domains in Vector DB:")
    domains = get_all_domains()
    for d in domains or ["(no domains yet)"]:
        print("-", d)

    while True:
        user_input = input("\nYou: ").strip()
    
        if not user_input:
            print("⚠️ Please enter a question.")
            continue

        if user_input.lower() in ("exit", "quit"):
            break

        # ---------------- Commands ----------------
        if user_input == "upload":
            path = input("PDF path: ")
            print(f"Ingested {ingest_document(path)} chunks.")
            continue

        if user_input == "list":
            print(list_indexed_files())
            continue

        if user_input == "clear":
            print(clear_database())
            continue

        # ---------------- Agent ----------------
        preferences = load_preferences(session_id)

        for event in agent.stream(
            {
                "messages": [("user", user_input)],
                "preferences": preferences,
                "last_domains": last_domains,
                "last_intent": last_intent,   # 🔥 CORRECT
            },
            config={"configurable": {"thread_id": session_id}},
        ):
            for out in event.values():
                if not isinstance(out, dict):
                    continue

                if "messages" in out:
                    print("\nAssistant:", out["messages"][-1].content)

                if "domains" in out:
                    last_domains = out["domains"]

                if "last_intent" in out:
                    last_intent = out["last_intent"]

        # ---------------- Preferences ----------------
        update_preferences(
            session_id=session_id,
            query=user_input,
            domains=last_domains,
        )


if __name__ == "__main__":
    main()
