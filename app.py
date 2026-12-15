import logging
from pathlib import Path
import re
from uuid import uuid4

from rag.memory import ChatStore

import streamlit as st


logger = logging.getLogger(__name__)
_INLINE_FORMAT_TAG = re.compile(
    r"</?(?:sup|sub|span|b|strong|i|em|u|small|mark)(?:\s+[^<>]*)?>",
    re.IGNORECASE,
)

st.set_page_config(
    page_title="Financial Documents Assistant",
    page_icon="✦",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def load_styles() -> None:
    stylesheet = Path(__file__).resolve().parent / "assets" / "styles.css"
    st.markdown(
        f"<style>{stylesheet.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )


def render_assistant_header() -> None:
    st.markdown(
        '<div class="assistant-name">AI Assistant</div>',
        unsafe_allow_html=True,
    )


def render_sources(sources: list[str]) -> None:
    if not sources:
        return

    # Distinct chunks can share a document, page and section.
    markers_by_label: dict[str, list[str]] = {}
    for source in sources:
        marker, _, label = source.partition("] ")
        label = _INLINE_FORMAT_TAG.sub("", label)
        markers_by_label.setdefault(label, []).append(marker.removeprefix("["))

    with st.expander("Sources", expanded=False):
        st.markdown("\n".join(
            f"- [{', '.join(markers)}] {label}"
            for label, markers in markers_by_label.items()
        ))


def render_message(message: dict) -> None:
    role = message["role"]

    with st.chat_message(role):
        if role == "assistant":
            render_assistant_header()
            if message.get("is_error"):
                st.error(message["content"])
            elif message.get("no_results"):
                st.info(message["content"])
            else:
                st.markdown(_INLINE_FORMAT_TAG.sub("", message["content"]))
                render_sources(message.get("sources", []))
        else:
            st.markdown(message["content"])

        st.caption(message["timestamp"])


def render_welcome() -> None:
    st.markdown(
        """
        <section class="welcome-screen">
            <h1 class="welcome-title">Ask your documents.</h1>
            <p class="welcome-copy">
                Ask about figures, tables, or trends in your indexed reports.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def conversation_history() -> list[dict[str, str]]:
    chat_id = st.session_state.get("chat_id")
    return ChatStore().history(chat_id) if chat_id else []


def queue_question() -> None:
    question = st.session_state.chat_prompt.strip()
    if question:
        st.session_state.pending_question = (question, uuid4().hex)


def clear_chat() -> None:
    st.session_state.chat_id = None
    st.session_state.saved_chat = None
    st.session_state.messages = []
    st.query_params.pop("chat", None)


def select_chat() -> None:
    chat_id = st.session_state.saved_chat
    st.session_state.chat_id = chat_id
    if chat_id:
        st.query_params["chat"] = chat_id
    else:
        st.query_params.pop("chat", None)


def answer_question(question: str, history: list[dict[str, str]]) -> dict:
    # Load retrieval and reranking after rendering the chat.
    from rag.pipeline import NoRelevantContextError, get_rag_result

    try:
        response = get_rag_result(question, chat_history=history)
    except NoRelevantContextError as error:
        return {"content": str(error), "no_results": True}
    return {"content": response.answer, "sources": response.sources}


def main() -> None:
    load_styles()
    store = ChatStore()
    chats = store.list_chats()
    titles = {chat["id"]: chat["title"] for chat in chats}
    if "chat_id" not in st.session_state:
        selected = st.query_params.get("chat")
        st.session_state.chat_id = selected if selected in titles else None
    pending = st.session_state.pop("pending_question", None)
    question = pending[0] if pending else ""
    if question:
        history = conversation_history()
        if not st.session_state.chat_id:
            st.session_state.chat_id = store.create_chat()
            st.query_params["chat"] = st.session_state.chat_id
        if not store.start_turn(st.session_state.chat_id, question, pending[1]):
            question = ""
        chats = store.list_chats()
        titles = {chat["id"]: chat["title"] for chat in chats}
    st.session_state.messages = store.messages(
        st.session_state.chat_id, active_turn_id=pending[1] if question else None
    ) if st.session_state.chat_id else []
    st.session_state.saved_chat = st.session_state.chat_id
    st.selectbox("Saved chats", [None, *titles], key="saved_chat", on_change=select_chat,
                 format_func=lambda key: titles.get(key, "New chat"), disabled=bool(question))

    with st.container(key="app-header"):
        header_column, action_column = st.columns([3, 1], vertical_alignment="center")
        with header_column:
            st.markdown(
                """
                <div class="app-topbar">
                    <div class="brand-mark" aria-hidden="true">✦</div>
                    <div>Document Assistant</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with action_column:
            if st.session_state.messages:
                st.button("New chat", on_click=clear_chat, disabled=bool(question))

    if st.session_state.messages:
        with st.container(key="chat-transcript"):
            for message in st.session_state.messages:
                render_message(message)
    else:
        render_welcome()

    st.chat_input("Ask about your documents", key="chat_prompt",
                  on_submit=queue_question, disabled=bool(question))
    if question:
        with st.chat_message("assistant"):
            with st.spinner("Searching your documents..."):
                try:
                    reply = answer_question(question, history)
                except Exception:
                    logger.exception("Document assistant could not answer a question")
                    reply = {
                        "content": "The document search is temporarily unavailable. Please try again.",
                        "is_error": True,
                    }
        store.finish_turn(pending[1], reply)
        st.rerun()


if __name__ == "__main__":
    main()
