from datetime import datetime
import logging
from pathlib import Path
import re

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


def current_timestamp() -> str:
    return datetime.now().astimezone().strftime("%H:%M")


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
    return [
        {"role": message["role"], "content": message["content"]}
        for message in st.session_state.messages
        if not (message.get("is_error") or message.get("no_results"))
    ]


def queue_question() -> None:
    question = st.session_state.chat_prompt.strip()
    if question:
        st.session_state.pending_question = question


def clear_chat() -> None:
    st.session_state.messages = []


def answer_question(question: str, history: list[dict[str, str]]) -> dict:
    # Render the UI before importing the backend and its model dependencies.
    from rag.pipeline import NoRelevantContextError, get_rag_result

    try:
        response = get_rag_result(question, chat_history=history)
    except NoRelevantContextError as error:
        return {"content": str(error), "no_results": True}
    return {"content": response.answer, "sources": response.sources}


def main() -> None:
    load_styles()
    st.session_state.setdefault("messages", [])
    question = st.session_state.pop("pending_question", "")
    if question:
        history = conversation_history()
        st.session_state.messages.append(
            {"role": "user", "content": question, "timestamp": current_timestamp()}
        )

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
        st.session_state.messages.append(
            {"role": "assistant", **reply, "timestamp": current_timestamp()}
        )
        st.rerun()


if __name__ == "__main__":
    main()
