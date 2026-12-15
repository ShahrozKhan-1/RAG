"""Offline regression tests for the contract between Gemini and query augmentation."""

import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rag import augmentation
from rag import config
from rag import retrieval
from rag.system_prompt import AUGMENTATION_SYSTEM_PROMPT


class QueryAugmentation(unittest.TestCase):
    def setUp(self):
        self.llm = Mock()
        replacement = patch.object(augmentation, "gemini_llm", self.llm)
        replacement.start()
        self.addCleanup(replacement.stop)
        self.augment = augmentation.augment_query

    def test_parses_original_lexical_and_table_queries_in_order(self):
        query = "What were gold reserves in June 2025?"
        lexical = "gold reserves June 2025 million US dollars"
        table = "Gold and Foreign Exchange Reserves, June 2025, Gold column"
        self.llm.return_value = f"{query}\r\n\r\n {lexical} \r\n{table}\n"
        self.assertEqual(self.augment(query), [query, lexical, table])
        self.assertEqual(self.llm.call_args.kwargs["system_prompt"], AUGMENTATION_SYSTEM_PROMPT)
        self.assertEqual(json.loads(self.llm.call_args.args[0]), {"query": query})

    def test_follow_up_sends_the_original_question_and_ordered_history(self):
        history = [
            {"role": "user", "content": "Show June gold reserves."},
            {"role": "assistant", "content": "6,844 million US dollars."},
        ]
        query = "اور جولائی میں؟"
        self.llm.return_value = ""
        self.augment(query, history)
        self.assertEqual(json.loads(self.llm.call_args.args[0]),
                         {"query": query, "chat_history": history})

    def test_incomplete_model_output_falls_back_to_original(self):
        for reply in ("", "   ", "one line", "one\n\ntwo"):
            with self.subTest(reply=reply):
                self.llm.return_value = reply
                self.assertEqual(self.augment("June reserves?"), ["June reserves?"])

    def test_augmentation_timeout_uses_the_original_question(self):
        self.llm.side_effect = TimeoutError
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.augment("June reserves?"), ["June reserves?"])

    def test_changed_first_line_cannot_replace_the_original(self):
        query = "Compare exports excluding petroleum in FY25."
        self.llm.return_value = (
            "Compare exports including petroleum in FY25.\n"
            "FY25 non-petroleum exports\nFY25 exports excluding petroleum by commodity"
        )
        self.assertEqual(self.augment(query)[0], query)

    def test_multiline_question_is_one_search(self):
        query = "Compare FY24 and FY25.\nUse net foreign assets, excluding gold."
        self.llm.return_value = f"{query}\nFY24 FY25 NFA excluding gold\nNet foreign assets by year"
        queries = self.augment(query)
        self.assertEqual(queries[0], query)
        self.assertLessEqual(len(queries), 3)

    def test_duplicate_lines_do_not_launch_duplicate_searches(self):
        self.llm.return_value = "Gold reserves?\ngold reserves in USD\ngold reserves in USD"
        queries = self.augment("Gold reserves?")
        self.assertEqual(queries[0], "Gold reserves?")
        self.assertEqual(len(queries), len(set(queries)))

    def test_extra_line_cannot_launch_a_fourth_search(self):
        self.llm.return_value = "Gold reserves?\nmonetary gold\ngold column\nextra commentary"
        queries = self.augment("Gold reserves?")
        self.assertEqual(queries[0], "Gold reserves?")
        self.assertLessEqual(len(queries), 3)
        self.assertNotIn("extra commentary", queries)

    def test_gemini_text_split_across_blocks_still_produces_three_searches(self):
        query = "What does M2 include?"
        expected = [query, "broad money M2 components", "broad money definition"]
        reply = SimpleNamespace(content=[
            {"type": "text", "text": query + "\nbroad mon"},
            {"type": "text", "text": "ey M2 components\nbroad money definition"},
        ])
        with patch.object(config, "get_gemini_model") as client:
            client.return_value.invoke.return_value = reply
            self.llm.side_effect = config.gemini_llm
            self.assertEqual(self.augment(query), expected)

    def test_replayed_rewrites_retrieve_real_instead_of_nominal_exchange_rate_definition(self):
        from tests.test_ingestion import ing, report_page

        # PDF page 154 contains both definitions as well as unrelated glossary entries.
        with tempfile.TemporaryDirectory() as directory:
            raw = report_page(directory, 153, "glossary.pdf")
        chunks = ing.split_oversized_chunks(ing.merge_headings(raw))
        corpus = Mock()
        corpus.count.return_value = len(chunks)
        corpus.get.return_value = {
            "ids": [chunk["id"] for chunk in chunks],
            "documents": [chunk["text"] for chunk in chunks],
            "metadatas": [chunk["metadata"] for chunk in chunks],
        }
        replacement = patch.object(retrieval, "get_vector_store", return_value=corpus)
        replacement.start()
        self.addCleanup(replacement.stop)
        bm25 = retrieval._bm25_retrieve

        self.llm.return_value = (
            "What is REER?\nreal effective exchange rate REER trade weights\n"
            "real effective exchange rate glossary definition basket of goods"
        )
        queries = self.augment("What is REER?")
        self.assertEqual(len(queries), 3)
        for rewrite in queries[1:]:
            with self.subTest(rewrite=rewrite):
                hits = bm25(rewrite, n_results=1)
                self.assertTrue(hits)
                self.assertIn("Real Effective Exchange Rate:", hits[0]["text"])
                self.assertIn("price of a basket of goods", hits[0]["text"])

    def test_recall_and_clarification_routes(self):
        for response in ("RECALL", "CLARIFY: Lending or reserves?"):
            with self.subTest(response=response):
                self.llm.return_value = response
                self.assertEqual(self.augment("What did I ask first?"), response)
