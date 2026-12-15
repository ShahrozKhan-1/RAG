"""Exercise the Streamlit chat without live model or index dependencies."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest


class NoRelevantContextError(Exception):
    pass


class ChatUI(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        db_patch = patch("rag.memory.CHAT_DB", Path(directory.name) / "chats.sqlite3")
        db_patch.start()
        self.addCleanup(db_patch.stop)
        self.backend = Mock(return_value=SimpleNamespace(
            answer="The June value was 6,844 million US dollars [1].",
            sources=["[1] report.pdf, page 122", "[2] report.pdf, page 122"],
        ))
        backend_module = SimpleNamespace(
            get_rag_result=self.backend,
            NoRelevantContextError=NoRelevantContextError,
        )
        module_patch = patch.dict(sys.modules, {"rag.pipeline": backend_module})
        module_patch.start()
        self.addCleanup(module_patch.stop)
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        self.app = AppTest.from_file(str(app_path)).run()
        self.assertFalse(self.app.exception)

    def submit(self, question):
        self.app.chat_input[0].set_value(question).run()
        self.assertFalse(self.app.exception)

    def test_blank_question_leaves_the_welcome_screen(self):
        self.submit("   ")
        self.backend.assert_not_called()
        self.assertFalse(self.app.chat_message)

    def test_follow_up_sources_and_new_chat(self):
        self.submit("  June gold reserves?  ")
        self.backend.assert_called_once_with("June gold reserves?", chat_history=[])
        self.assertEqual(len(self.app.chat_message), 2)
        sources = self.app.expander[0]
        self.assertEqual(sources.label, "Sources")
        self.assertEqual(sources.markdown[0].value, "- [1, 2] report.pdf, page 122")

        self.submit("And July?")
        self.backend.assert_called_with("And July?", chat_history=[
            {"role": "user", "content": "June gold reserves?"},
            {"role": "assistant", "content": self.backend.return_value.answer},
        ])
        self.assertEqual(len(self.app.chat_message), 4)

        self.app.button[0].click().run()
        self.assertFalse(self.app.chat_message)
        self.submit("What is broad money?")
        self.backend.assert_called_with("What is broad money?", chat_history=[])

    def test_pdf_formatting_tags_are_removed_from_headings_and_sources(self):
        title = "Development Finance Institutions operating in Pakistan (as on 30<SUP>th</SUP> June, 2025)"
        clean_title = title.replace("<SUP>th</SUP>", "th")
        self.backend.return_value.answer = f"## {title}\n\nThe threshold is < 5% [1]."
        self.backend.return_value.sources = [f"[1] report.pdf, {title}"]

        self.submit("Which institutions were operating in June 2025?")

        self.assertEqual(self.app.chat_message[1].markdown[1].value,
                         f"## {clean_title}\n\nThe threshold is < 5% [1].")
        self.assertEqual(self.app.expander[0].markdown[0].value, f"- [1] report.pdf, {clean_title}")

    def test_empty_results_and_backend_error_allow_another_question(self):
        self.backend.side_effect = NoRelevantContextError("No relevant passages.")
        self.submit("Missing period?")
        self.assertEqual(self.app.info[0].value, "No relevant passages.")
        self.assertFalse(self.app.expander)

        self.backend.side_effect = RuntimeError("Internal service detail")
        with self.assertLogs(level="ERROR"):
            self.submit("Try another period?")
        self.assertIn("Please try again", self.app.error[0].value)
        self.assertFalse(self.app.chat_input[0].proto.disabled)
        self.assertFalse(self.app.expander)

        self.backend.side_effect = None
        self.submit("What about June?")
        self.backend.assert_called_with("What about June?", chat_history=[
            {"role": "user", "content": "Missing period?"},
            {"role": "user", "content": "Try another period?"},
        ])
        self.assertEqual(self.app.expander[0].label, "Sources")

    def test_reopened_chat_restores_transcript_and_history(self):
        self.submit("June excluding zero markup and inter-FIs?")
        chat_id = self.app.query_params["chat"]
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        reopened = AppTest.from_file(str(app_path))
        reopened.query_params["chat"] = chat_id
        self.app = reopened.run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.chat_message), 2)
        self.submit("Use those same exclusions for July")
        self.assertEqual(self.backend.call_args.kwargs["chat_history"][0]["content"],
                         "June excluding zero markup and inter-FIs?")

    def test_reopening_pending_question_does_not_resubmit(self):
        from rag.memory import ChatStore

        store = ChatStore()
        chat_id = store.create_chat()
        store.start_turn(chat_id, "An interrupted question", "pending-turn")
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        reopened = AppTest.from_file(str(app_path))
        reopened.query_params["chat"] = chat_id
        reopened.run()
        self.assertFalse(reopened.exception)
        self.backend.assert_not_called()
        self.assertEqual(len(reopened.chat_message), 2)
        self.assertIn("retry", reopened.error[0].value)
