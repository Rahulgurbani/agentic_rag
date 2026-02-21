import numpy as np
from sentence_transformers import SentenceTransformer


_model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_text(text: str) -> np.ndarray:
    
    if not text:
        return np.zeros(384, dtype=np.float32)

    emb = _model.encode(
        text,
        normalize_embeddings=True
    )

    return np.array(emb, dtype=np.float32)
