import os
import shutil
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.domain_classifier import llm_domain_classify
from src.domain_registry import resolve_domain_from_embedding
from src.embeddings import embed_text

load_dotenv()

DB_PATH = "chroma_db"

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def get_vectorstore():
    return Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )


def ingest_document(file_path: str):
    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)

    
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )
    splits = splitter.split_documents(docs)

    print(f"[Ingest] Total chunks: {len(splits)}")

    
    doc_text = " ".join(
        d.page_content for d in docs[:3]
    )[:3000]

    doc_embedding = embed_text(doc_text)

    
    label_hint = llm_domain_classify(doc_text)

    domain = resolve_domain_from_embedding(
        doc_embedding,
        label_hint=label_hint
    )

    print(f"[Ingest] Domain resolved as: {domain}")

    
    for chunk in splits:
        chunk.metadata["domain"] = domain
        chunk.metadata["source"] = file_path

    
    store = get_vectorstore()
    store.add_documents(splits)

    return len(splits)


def clear_database():
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
        return "Database cleared."
    return "Database does not exist."


def list_indexed_files():
    try:
        store = get_vectorstore()
        data = store.get(include=["metadatas"])
        return list({m.get("source") for m in data["metadatas"] if m})
    except Exception:
        return []
