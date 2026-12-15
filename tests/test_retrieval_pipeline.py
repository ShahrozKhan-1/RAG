"""Offline coverage for combining search results and retaining table evidence."""

import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]


class RetrievalPipeline(unittest.TestCase):
    def setUp(self):
        self.store = Mock()
        self.augment = Mock()
        self.retrieve = Mock()
        self.rerank = Mock(side_effect=lambda query, chunks: chunks[:8])
        self.answer = Mock(return_value="Evidence [1]")
        config = SimpleNamespace(vector_store=self.store, embedding=None, gemini_llm=self.answer)
        with patch.dict(sys.modules, config=config):
            self.retrieval = runpy.run_path(str(ROOT / "retrieval.py"))
        with patch.dict(
            sys.modules,
            config=config,
            augmentation=SimpleNamespace(augment_query=self.augment),
            retrieval=SimpleNamespace(
                retrieve=self.retrieve, reciprocal_rank_scores=self.retrieval["reciprocal_rank_scores"]
            ),
            reranker=SimpleNamespace(rerank_chunks=self.rerank),
        ):
            self.get_result = runpy.run_path(str(ROOT / "main.py"))["get_rag_result"]

    def test_top_hits_from_each_rewrite_reach_reranking(self):
        self.augment.return_value = ["original", "lexical", "table"]
        self.retrieve.side_effect = lambda query: [
            {"id": f"{query}-{i}", "text": f"{query} passage {i}"} for i in range(12)
        ]
        self.get_result("original")
        candidates = self.rerank.call_args.kwargs["chunks"]
        self.assertEqual(len(candidates), 15)
        self.assertEqual([h["id"] for h in candidates[:3]], ["original-0", "lexical-0", "table-0"])

    def test_follow_up_is_reranked_with_a_standalone_query(self):
        self.augment.return_value = ["And July?", "What were gold reserves in July?"]
        self.retrieve.return_value = [{"id": "gold", "text": "July gold reserves"}]
        self.get_result("And July?", [{"role": "user", "content": "What were June gold reserves?"}])
        self.assertEqual(self.rerank.call_args.kwargs["query"], "What were gold reserves in July?")
        self.assertIn("Current user question:\nAnd July?", self.answer.call_args.kwargs["query"])

    def test_table_siblings_cannot_displace_direct_hits(self):
        ids = [f"chunk-{i}" for i in range(8)]
        table = {"table_ids": ["table-1"]}
        corpus = {"ids": ids, "documents": ids, "metadatas": [table] * len(ids)}
        seeds = [
            {"id": ids[0], "text": ids[0], "metadata": table},
            {"id": "direct", "text": "independent passage", "metadata": {}},
        ]
        expanded = self.retrieval["_expand_table_siblings"](seeds, max_total=3, corpus=corpus)
        self.assertEqual(expanded[:2], seeds)
        self.assertEqual(len(expanded), 3)

    def test_numbered_heading_helps_search_a_table_fragment_with_only_a_unit_caption(self):
        page = {"file_path": "report.pdf", "page_start": 116, "page_end": 116}
        table = {**page, "table_ids": ["table-1"]}
        row = "<table><tr><td>FY25 | Jun</td><td>285.2604</td></tr></table>"
        self.store.get.return_value = {
            "ids": ["heading", "row"],
            "documents": ["###### **9.3 Monthly Average Exchange Rates – Open Market**", row],
            "metadatas": [{**page, "types": ["heading"]}, table],
        }
        hits = self.retrieval["_bm25_retrieve"]("open-market June FY25", n_results=2)
        self.assertEqual(hits[0]["id"], "row")
        self.assertIn("Open Market", hits[0]["text"])
        self.assertIn("285.2604", hits[0]["text"])
