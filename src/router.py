from src.embeddings import embed_text
from src.domain_registry import load_registry
from src.domain_classifier import get_llm
from src.preferences import update_preferences

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import json


MIN_CONFIDENCE = 0.25
SINGLE_DOMAIN_GAP = 0.12



def is_same_topic_with_llm(query: str, last_answer_focus: str | None) -> bool:
    if not last_answer_focus:
        return False

    llm = get_llm()

    system_prompt = """
You are a topic continuity classifier.

Task:
Determine whether the user's question is about the SAME topic
as the previous answer focus.

Rules:
- If clearly same topic → true
- If clearly new topic → false
- If ambiguous → false
- Do NOT infer or extend topics
- Respond ONLY in JSON

Output:
{ "same_topic": true/false }
"""

    user_prompt = f"""
Previous answer focus:
{last_answer_focus}

User query:
{query}
"""

    response = llm.invoke([
        ("system", system_prompt),
        ("user", user_prompt),
    ])

    try:
        return json.loads(response.content)["same_topic"]
    except Exception:
        return False



def ground_query_with_llm(raw_query: str, last_answer_focus: str) -> dict:
    llm = get_llm()

    system_prompt = """
You are a conversation grounding agent.

Task:
If the query depends on previous context, rewrite it into a
fully explicit, self-contained query within the same topic.

Rules:
- NEVER introduce new topics
- NEVER answer the question
- Output ONLY valid JSON

Output:
{
  "needs_grounding": true/false,
  "grounded_query": "<query>"
}
"""

    user_prompt = f"""
Previous answer focus:
{last_answer_focus}

User query:
{raw_query}
"""

    response = llm.invoke([
        ("system", system_prompt),
        ("user", user_prompt),
    ])

    try:
        data = json.loads(response.content)

        if not data.get("needs_grounding", False):
            return {
                "needs_grounding": False,
                "grounded_query": raw_query
            }

        return {
            "needs_grounding": True,
            "grounded_query": data.get("grounded_query", raw_query)
        }

    except Exception:
        return {
            "needs_grounding": False,
            "grounded_query": raw_query
        }



def select_domains_by_similarity(query: str, margin: float = 0.05):
    registry = load_registry()
    if not registry:
        return [], []

    query_emb = embed_text(query)
    scored = []

    for domain, data in registry.items():
        centroid = np.array(data["centroid"], dtype=np.float32)
        score = cosine_similarity([query_emb], [centroid])[0][0]

        if score >= MIN_CONFIDENCE:
            scored.append((domain, score))

    if not scored:
        return [], []

    scored.sort(key=lambda x: x[1], reverse=True)
    top_score = scored[0][1]

    domains = [d for d, s in scored if (top_score - s) <= margin]
    scores = [s for _, s in scored]

    return domains, scores



def router_node(state, config):
    raw_query = state["messages"][-1].content.strip()
    last_answer_focus = state.get("last_answer_focus")
    session_id = config["configurable"]["thread_id"]

    same_topic = is_same_topic_with_llm(
        query=raw_query,
        last_answer_focus=last_answer_focus
    )

  
    if same_topic and last_answer_focus:
        grounding = ground_query_with_llm(
            raw_query=raw_query,
            last_answer_focus=last_answer_focus
        )
        final_query = grounding["grounded_query"]
    else:
        final_query = raw_query
        last_answer_focus = None  

    print("DEBUG | raw_query:", raw_query)
    print("DEBUG | last_answer_focus:", state.get("last_answer_focus"))
    print("DEBUG | same_topic:", same_topic)
    print("DEBUG | final_query:", final_query)

    
    domains, scores = select_domains_by_similarity(final_query)

    if len(scores) > 1 and (scores[0] - scores[1]) >= SINGLE_DOMAIN_GAP:
        domains = [domains[0]]

    preferences = update_preferences(
        session_id=session_id,
        query=final_query,
        domains=domains
    )

    return {
        "query": final_query,
        "last_intent": final_query,
        "use_retrieval": True,
        "domains": domains,
        "last_domains": domains,
        "preferences": preferences,
        
    }
