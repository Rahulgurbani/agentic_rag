import json
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from src.embeddings import embed_text

REGISTRY_PATH = "domains.json"


MERGE_THRESHOLD = 0.75


def load_registry() -> dict:
    if not os.path.exists(REGISTRY_PATH):
        return {}
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_registry(registry: dict):
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)


def _to_np(x):
    return np.array(x, dtype=np.float32)


def _choose_domain_name(topic: str) -> str:
   
    if topic.endswith("ology"):
        return topic.replace("ology", "")
    if topic.endswith("ics"):
        return topic[:-1]
    return topic


def resolve_domain(topic: str) -> str:
    
    registry = load_registry()
    topic_emb = embed_text(topic)

    best_domain = None
    best_score = 0.0

    for domain, data in registry.items():
        centroid = _to_np(data["centroid"])
        score = cosine_similarity([topic_emb], [centroid])[0][0]

        if score > best_score:
            best_score = score
            best_domain = domain

    
    if best_domain and best_score >= MERGE_THRESHOLD:
        data = registry[best_domain]

        if topic not in data["topics"]:
            data["topics"].append(topic)

        
        new_centroid = 0.95 * _to_np(data["centroid"]) + 0.05 * topic_emb
        data["centroid"] = new_centroid.tolist()

        save_registry(registry)
        return best_domain

    
    domain_name = _choose_domain_name(topic)
    registry[domain_name] = {
        "centroid": topic_emb.tolist(),
        "topics": [topic]
    }

    save_registry(registry)
    return domain_name


def get_all_domains() -> list[str]:
    return sorted(load_registry().keys())
