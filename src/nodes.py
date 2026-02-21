from src.database import get_vectorstore
from src.domain_classifier import get_llm
from src.state import AgentState
from src.preferences import load_preferences



def deduplicate_chunks(
    chunks: list[str],
    max_chunks: int = 4,
    prefix_len: int = 120
) -> list[str]:
    if not chunks:
        return []

    seen = set()
    unique_chunks = []

    for chunk in chunks:
        if not chunk or not isinstance(chunk, str):
            continue

        key = chunk[:prefix_len].strip().lower()
        if key in seen:
            continue

        seen.add(key)
        unique_chunks.append(chunk.strip())

        if len(unique_chunks) >= max_chunks:
            break

    return unique_chunks



def build_base_system_prompt(preferences: dict | None = None) -> str:
    prompt = (
        "You are a domain-specific assistant operating in STRICT RAG mode.\n\n"

        "CRITICAL OPERATING RULES:\n"
        "- You MUST answer using ONLY the provided context.\n"
        "- You MUST NOT use general knowledge or outside information.\n"
        "- You MUST NOT add new facts, definitions, or examples.\n"
        "- You MAY rephrase, restructure, or simplify sentences "
        "ONLY to improve clarity and readability.\n"
        "- Rephrasing must preserve the exact meaning of the context.\n"
        "- If the context does NOT contain the answer, respond with:\n"
        "  \"The provided context does not contain enough information to answer this question.\"\n\n"

        "ANSWER STYLE POLICY (STRICT PRIORITY ORDER):\n"
        "1. If the user explicitly specifies an answer style "
        "(short, brief, one line, summarize, detailed, deep, in detail), "
        "you MUST follow it exactly.\n"
        "2. If no explicit instruction exists, apply stored user preferences.\n"
        "3. If no preferences exist, use default behavior.\n\n"

        "DEFAULT BEHAVIOR:\n"
        "- Medium detail (2–4 clear sentences).\n\n"
    )

    if preferences:
        prompt += (
            "STORED USER PREFERENCES "
            "(APPLY ONLY WHEN NO EXPLICIT INSTRUCTION EXISTS):\n"
            f"- Preferred detail level: {preferences.get('detail_level', 'medium')}\n"
            f"- Preferred answer style: {preferences.get('answer_style', 'neutral')}\n"
            f"- Preferred format: {preferences.get('format', 'paragraph')}\n\n"
        )

    prompt += (
        "STRICT CONTEXT FIDELITY RULES:\n"
        "- You may paraphrase sentences for better flow or clarity.\n"
        "- You may reorder points if it improves readability.\n"
        "- You must not introduce any concept not explicitly present in the context.\n"
        "- You must not infer causes, effects, or relationships unless stated in the context.\n"
        "- The answer must be fully traceable to the provided context.\n"
    )

    return prompt


def extract_answer_focus(answer: str) -> str:
    """
    Extract the SINGLE core subject the answer is about.
    Used ONLY for reference memory anchoring.
    """
    llm = get_llm()

    system_prompt = """
You extract the MAIN SUBJECT of an answer.

STRICT RULES:
- Return ONLY the core concept being explained.
- 2-6 words maximum.
- No metaphors.
- No examples.
- No adjectives.
- No punctuation.
- No explanation.
"""

    response = llm.invoke([
        ("system", system_prompt),
        ("user", answer),
    ])

    return response.content.strip().lower()



def retrieve_node(state: AgentState):
    if state.get("use_retrieval") is False:
        return {
            "documents": [],
            "sources": [],
        }

    query = state["query"]
    domains = state.get("domains")
    store = get_vectorstore()

    docs = []

    if domains:
        for d in domains:
            docs.extend(
                store.as_retriever(
                    search_kwargs={"k": 5, "filter": {"domain": d}}
                ).invoke(query)
            )

        return {
            "documents": [d.page_content for d in docs],
            "sources": domains if docs else [],
        }

    docs = store.as_retriever(k=6).invoke(query)

    return {
        "documents": [d.page_content for d in docs],
        "sources": ["global"] if docs else [],
    }



def generate_node(state: AgentState, config):
    llm = get_llm()

    query = state.get("query", "")
    raw_docs = state.get("documents", [])
    use_retrieval = state.get("use_retrieval", False)
    preferences = state.get("preferences", {})

    system_prompt = build_base_system_prompt(preferences)

    
    context_block = ""
    if use_retrieval and raw_docs:
        clean_docs = deduplicate_chunks(raw_docs)
        if clean_docs:
            context_block = (
                "\n\nRELEVANT CONTEXT (optional reference):\n"
                + "\n\n".join(clean_docs)
            )

    response = llm.invoke([
        ("system", system_prompt + context_block),
        ("user", query),
    ])

    answer_text = response.content.strip()

    
    answer_focus = extract_answer_focus(answer_text)

    return {
        "messages": [
            type(response)(content=answer_text)
        ],
        "last_answer_focus": answer_focus
    }
