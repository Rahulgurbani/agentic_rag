import os
from langchain_groq import ChatGroq

_llm = None

def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGroq(
            model="llama-3.1-8b-instant",
            temperature=0
        )
    return _llm

def llm_domain_classify(text: str) -> str | None:
    llm = get_llm()

    prompt = f"""
    Identify the most relevant knowledge domain for the text.
    Return ONE short domain name only.

    Text:
    {text[:2000]}
    """

    domain = llm.invoke(prompt).content.strip().lower()
    return domain if domain.isalpha() else None
