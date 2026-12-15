"""Offline coverage for combining search results and retaining table evidence."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest
from unittest.mock import Mock, patch

from rag import pipeline as main
from rag import retrieval


class RetrievalPipeline(unittest.TestCase):
    def setUp(self):
        self.store = Mock()
        self.augment = Mock()
        self.retrieve = Mock()
        self.rerank = Mock(side_effect=lambda query, chunks: chunks[:8])
        self.answer = Mock(return_value="Evidence [1]")
        self.store.get.return_value = {"ids": [], "documents": [], "metadatas": []}
        for target, value in [
            ("rag.retrieval.get_vector_store", Mock(return_value=self.store)),
            ("rag.pipeline.augment_query", self.augment),
            ("rag.pipeline.retrieve", self.retrieve),
            ("rag.pipeline.rerank_chunks", self.rerank),
            ("rag.pipeline.gemini_llm", self.answer),
        ]:
            replacement = patch(target, value)
            replacement.start()
            self.addCleanup(replacement.stop)

    def test_top_hits_from_each_rewrite_reach_reranking(self):
        self.augment.return_value = ["original", "lexical", "table"]
        self.retrieve.side_effect = lambda query, **kwargs: [
            {"id": f"{query}-{i}", "text": f"{query} passage {i}"} for i in range(12)
        ]
        main.get_rag_result("original")
        candidates = self.rerank.call_args.kwargs["chunks"]
        self.assertEqual(len(candidates), 15)
        self.assertEqual([h["id"] for h in candidates[:3]], ["original-0", "lexical-0", "table-0"])

    def test_follow_up_is_reranked_with_a_standalone_query(self):
        self.augment.return_value = ["And July?", "What were gold reserves in July?"]
        self.retrieve.return_value = [{"id": "gold", "text": "July gold reserves"}]
        main.get_rag_result("And July?", [{"role": "user", "content": "What were June gold reserves?"}])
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
        expanded = retrieval._expand_table_siblings(seeds, max_total=3, corpus=corpus)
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
        hits = retrieval._bm25_retrieve("open-market June FY25", n_results=2)
        self.assertEqual(hits[0]["id"], "row")
        self.assertIn("Open Market", hits[0]["text"])
        self.assertIn("285.2604", hits[0]["text"])

    def test_preparation_is_shared_and_results_follow_query_order(self):
        self.augment.return_value = ["original", "rewrite"]
        rewrite_finished = Event()

        def search(query, *, prepared):
            if query == "original":
                self.assertTrue(rewrite_finished.wait(5))
            else:
                rewrite_finished.set()
            return [{"id": query, "text": query}]

        self.retrieve.side_effect = search
        result = main.get_rag_result("original")
        self.store.get.assert_called_once()
        snapshots = [call.kwargs["prepared"] for call in self.retrieve.call_args_list]
        self.assertIs(snapshots[0], snapshots[1])
        candidates = self.rerank.call_args.kwargs["chunks"]
        self.assertEqual([hit["id"] for hit in candidates], ["original", "rewrite"])
        prompt = self.answer.call_args.kwargs["query"]
        for source in result.sources:
            self.assertIn(source, prompt)

    def test_prepared_search_matches_standalone_search_and_refreshes(self):
        self.store.get.side_effect = lambda **kwargs: {
            "ids": ["b", "a", "c"],
            "documents": ["gold June", "gold June", "gold July"],
            "metadatas": [{"table_ids": ["table"]}, {}, {"table_ids": ["table"]}],
        }
        self.store.query.return_value = {
            "ids": [["c", "a", "b"]],
            "documents": [["gold July", "gold June", "gold June"]],
            "metadatas": [[{"table_ids": ["table"]}, {}, {"table_ids": ["table"]}]],
            "distances": [[0.1, 0.2, 0.3]],
        }
        with patch.object(retrieval, "embedding", return_value=[1., 0.]):
            expected = retrieval.retrieve("gold June", k=2)
            self.store.get.reset_mock()
            with patch.object(retrieval, "_tokenize", wraps=retrieval._tokenize) as tokenize:
                prepared = retrieval.prepare_corpus()
                with ThreadPoolExecutor(max_workers=2) as executor:
                    results = list(executor.map(
                        lambda query: retrieval.retrieve(query, k=2, prepared=prepared),
                        ["gold June", "gold June"],
                    ))
                self.assertEqual(tokenize.call_count, 5)
            self.assertEqual(results, [expected, expected])
            self.store.get.assert_called_once()
            self.store.get.side_effect = None
            self.store.get.return_value = {"ids": [], "documents": [], "metadatas": []}
            self.assertEqual(retrieval.retrieve("gold June"), [])
