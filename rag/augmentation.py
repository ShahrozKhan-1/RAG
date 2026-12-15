import json
import logging

from httpx import TransportError
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError

from .config import gemini_llm
from .system_prompt import AUGMENTATION_SYSTEM_PROMPT


logger = logging.getLogger(__name__)


def augment_query(
    query: str,
    chat_history: list[dict[str, str]] | None = None,
) -> list[str] | str:
    if not query:
        print("Please enter a question.")
        return ""

    payload = {"query": query}
    if chat_history:
        payload["chat_history"] = chat_history

    try:
        augmented_response = gemini_llm(
            json.dumps(payload, ensure_ascii=False),
            system_prompt=AUGMENTATION_SYSTEM_PROMPT,
        )
    except (ChatGoogleGenerativeAIError, TransportError, TimeoutError) as error:
        logger.warning("Query augmentation failed (%s); using the original question", type(error).__name__)
        return [query]

    if augmented_response and (augmented_response.strip() == "RECALL" or augmented_response.strip().startswith("CLARIFY:")):
        return augmented_response.strip()

    if not augmented_response:
        return [query]

    # A model may copy a multiline question literally or flatten it to one line.
    response_lines = [line.strip() for line in augmented_response.splitlines() if line.strip()]
    original_lines = [line.strip() for line in query.splitlines() if line.strip()]
    copy_length = len(original_lines) if response_lines[:len(original_lines)] == original_lines else 1
    rewrites = response_lines[copy_length:copy_length + 2]
    if len(rewrites) < 2:
        return [query]
    return list(dict.fromkeys([query, *rewrites]))
