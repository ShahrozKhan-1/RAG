import os
from pathlib import Path
from threading import Lock

import chromadb
import requests
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

CHROMA_DIR = PROJECT_ROOT / "chroma_db"
CHROMA_COLLECTION = "financial_pdfs"

EMBEDDING_API_URL = os.getenv("EMBEDDING_API_URL")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")

_gemini_chat_model = None
_chroma_client = None
_vector_store = None
_gemini_lock = Lock()
_chroma_lock = Lock()


def get_gemini_model():
    global _gemini_chat_model
    with _gemini_lock:
        if _gemini_chat_model is None:
            _gemini_chat_model = ChatGoogleGenerativeAI(
                model=os.getenv("GEMINI_MODEL"),
                google_api_key=os.getenv("GEMINI_API_KEY"),
            )
        return _gemini_chat_model


def get_chroma_client():
    global _chroma_client
    with _chroma_lock:
        if _chroma_client is None:
            _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        return _chroma_client


def get_vector_store():
    global _vector_store
    client = get_chroma_client()
    with _chroma_lock:
        if _vector_store is None:
            # Preserve existing settings and the original default for new indexes.
            _vector_store = client.get_or_create_collection(name=CHROMA_COLLECTION)
        return _vector_store


def embedding(text: str) -> list[float]:
    response = requests.post(
        EMBEDDING_API_URL,
        json={
            "model": EMBEDDING_MODEL_NAME,
            "input": text,
        },
        timeout=120,
    )
    response.raise_for_status()

    response_data = response.json()
    embeddings = response_data.get("data", [])

    if len(embeddings) != 1:
        raise ValueError(f"Expected 1 embedding, received {len(embeddings)}")

    embedding_vector = embeddings[0].get("embedding")
    if not isinstance(embedding_vector, list) or not embedding_vector:
        raise ValueError("API returned an invalid embedding vector")

    return embedding_vector


def gemini_llm(query: str, system_prompt: str | None = None) -> str:
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": query})

    response = get_gemini_model().invoke(input=messages)
    if isinstance(response.content, str):
        return response.content
    return "".join(
        block if isinstance(block, str) else block["text"]
        for block in response.content
        if isinstance(block, str)
        or (block.get("type") == "text" and not block.get("extras", {}).get("thought"))
    )
