"""Saved transcript, recovery, compaction, and recall regressions."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rag import memory, pipeline


class SavedMemory(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "chats.sqlite3"
        self.store = memory.ChatStore(self.path)
        self.chat = self.store.create_chat()

    def test_reopen_idempotence_and_unfinished_turn(self):
        self.assertTrue(self.store.start_turn(self.chat, "June excluding gold?", "turn"))
        self.assertFalse(self.store.start_turn(self.chat, "June excluding gold?", "turn"))
        reopened = memory.ChatStore(self.path)
        self.assertEqual(len(reopened.messages(self.chat)), 2)
        self.assertTrue(reopened.messages(self.chat)[1]["is_error"])
        reply = {"content": "June answer", "sources": ["[1] report.pdf, page 80"]}
        self.assertTrue(reopened.finish_turn("turn", reply))
        self.assertFalse(reopened.finish_turn("turn", {"content": "Duplicate"}))
        self.assertEqual(reopened.messages(self.chat)[1]["sources"], reply["sources"])
        self.assertEqual(reopened.history(self.chat)[0]["content"], "June excluding gold?")
        other = reopened.create_chat()
        self.assertEqual(reopened.history(other), [])
        self.assertEqual(len(reopened.list_chats()), 2)

    def test_failed_reply_remains_visible_and_out_of_working_history(self):
        self.store.start_turn(self.chat, "Question", "failed")
        self.store.finish_turn("failed", {"content": "Backend failure", "is_error": True})
        self.assertEqual(self.store.messages(self.chat)[1]["content"], "Backend failure")
        self.assertEqual(list(self.store.history(self.chat)), [{"role": "user", "content": "Question"}])

    def test_persisted_summary_and_exact_recall_use_original_transcript(self):
        first = "Use excluding zero markup and excluding inter-FIs."
        for i in range(12):
            self.store.start_turn(self.chat, first if i == 0 else "Question " + "q" * 1000, str(i))
            self.store.finish_turn(str(i), {"content": "answer " + "a" * 1000})
        history = self.store.history(self.chat)
        with patch.object(memory, "gemini_llm", return_value="Both exclusions apply.") as summarize:
            compact = memory.working_history(history)
            self.assertLessEqual(sum(len(m["content"]) for m in compact), 16000)
            memory.working_history(memory.ChatStore(self.path).history(self.chat))
            summarize.assert_called_once()
        with patch.object(pipeline, "augment_query", return_value="RECALL"),                 patch.object(pipeline, "prepare_corpus", side_effect=AssertionError("Unexpected PDF access")),                 patch.object(pipeline, "gemini_llm", return_value="You asked: " + first) as answer:
            result = pipeline.get_rag_result("What did I ask first?", self.store.history(self.chat))
        self.assertEqual(result.sources, [])
        self.assertEqual(json.loads(answer.call_args.args[0])["history"][0]["content"], first)

    def test_clarification_skips_retrieval(self):
        with patch.object(pipeline, "augment_query", return_value="CLARIFY: Which comparison?"),                 patch.object(pipeline, "prepare_corpus", side_effect=AssertionError("Unexpected PDF access")):
            result = pipeline.get_rag_result("Use those exclusions for July")
        self.assertEqual(result.answer, "Which comparison?")
        self.assertEqual(result.sources, [])

    def test_active_turn_hides_only_its_own_pending_notice(self):
        self.store.start_turn(self.chat, "Active question", "active")
        self.store.start_turn(self.chat, "Question from another tab", "other")
        messages = self.store.messages(self.chat, active_turn_id="active")
        self.assertEqual([m["role"] for m in messages], ["user", "user", "assistant"])
        self.assertIn("no completed reply", messages[-1]["content"])
