import json
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

REGISTRY_PATH = "domains.json"


MERGE_THRESHOLD = 0.75


def load_registry() -> dict:
    if not os.path.exists(REGISTRY_PATH):
        return {}
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    
    if isinstance(data, list):
        return {}

    return data


def save_registry(registry: dict):
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)


def resolve_domain_from_embedding(
    doc_embedding: np.ndarray,
    label_hint: str | None = None
) -> str:
   
    registry = load_registry()

    best_domain = None
    best_score = 0.0

    for domain, data in registry.items():
        centroid = np.array(data["centroid"], dtype=np.float32)
        score = cosine_similarity([doc_embedding], [centroid])[0][0]

        if score > best_score:
            best_score = score
            best_domain = domain

    
    if best_domain and best_score >= MERGE_THRESHOLD:
        old_centroid = np.array(
            registry[best_domain]["centroid"],
            dtype=np.float32
        )
        new_centroid = 0.95 * old_centroid + 0.05 * doc_embedding
        registry[best_domain]["centroid"] = new_centroid.tolist()

        save_registry(registry)
        return best_domain

    
    domain_name = label_hint or f"domain_{len(registry) + 1}"

    registry[domain_name] = {
        "centroid": doc_embedding.tolist(),
        "topics": []
    }

    save_registry(registry)
    return domain_name


def get_all_domains() -> list[str]:
    return sorted(load_registry().keys())
