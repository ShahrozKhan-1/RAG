"""Exercise ingestion without importing the application's live configuration."""

import importlib.util
import io
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import chromadb
import pymupdf
import pymupdf4llm  # Load once outside the temporary sys.modules patch.


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "data/reports-annual-aarFY25-Statistical-Supplement-Complete-Statistical-Supplement.pdf"


def load_ingestion():
    # config.py creates a persistent collection and Gemini client at import time.
    config = ModuleType("config")
    config.CHROMA_COLLECTION = "ingestion_tests"
    config.CHROMA_DIR = None
    config.EMBEDDING_API_URL = None
    config.EMBEDDING_MODEL_NAME = None
    config.vector_store = None
    config.embedding = Mock(side_effect=AssertionError("Unexpected embedding request"))
    spec = importlib.util.spec_from_file_location("offline_ingestion", ROOT / "ingestion.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, config=config):
        spec.loader.exec_module(module)
    return module


ing = load_ingestion()


def chunk(text, key="c0", source="a.pdf"):
    return dict(id=key, text=text, metadata=dict(
        file_path=source, page_start=1, page_end=1, table_ids=["t0"],
        section_path=[], token_count=ing.count_tokens(text),
    ))


def report_page(directory, index, name):
    path = Path(directory) / name
    with pymupdf.open(REPORT) as source, pymupdf.open() as page:
        page.insert_pdf(source, from_page=index, to_page=index)
        page.save(path)
    return ing.chunk_pdf(str(path))


class Splitting(unittest.TestCase):
    def test_no_header_does_not_repeat_data(self):
        rows = [f"<tr><td>{i}</td></tr>" for i in range(50)]
        parts = ing.split_text("<table>" + "".join(rows) + "</table>", 60)
        self.assertGreater(len(parts), 1)
        self.assertEqual(re.findall(r"<tr>.*?</tr>", "".join(parts)), rows)

    def test_explicit_header_and_extra_level_are_both_repeated(self):
        text = ("<table><thead><tr><th>Reserves</th></tr></thead><tbody>"
                "<tr><th>Gold</th></tr>" + "<tr><td>42</td></tr>" * 50 + "</tbody></table>")
        parts = ing.split_text(text, 60)
        self.assertGreater(len(parts), 1)
        for part in parts:
            self.assertIn("Gold", part.split("</thead>")[0])
            self.assertEqual(part.count("Reserves"), 1)

    def test_year_resets_at_unrelated_rows(self):
        labels = ["2024 Nov", "Dec", "Total", "Jan", "2025 Feb", "Mar"]
        rows = [f"<tr><td>{label}</td></tr>" for label in labels]
        self.assertEqual(ing._period_context(rows), ["", "Year: 2024\n", "", "", "", "Year: 2025\n"])

    def test_missing_pdf(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(FileNotFoundError):
            ing.chunk_pdf(str(Path(directory) / "missing.pdf"))

    def test_small_table_intact(self):
        item = chunk("<table><tr><td>(12)</td></tr></table>")
        self.assertEqual(ing.split_oversized_chunks([item]), [item])

    def test_long_paragraph_preserves_words_and_unbroken_data(self):
        text = "FY25 deposits " * 220 + "9" * 2000
        parts = ing.split_oversized_chunks([chunk(text)])
        self.assertGreater(len(parts), 1)
        self.assertEqual("".join(p["text"].replace(" ", "") for p in parts),
                         text.replace(" ", ""))
        for p in parts:
            self.assertLessEqual(ing.count_tokens(ing.PREFIX + p["text"]), ing.MAX_TOKENS)

    def test_merge_heading_only_before_table(self):
        table = "<table><tr><td>12</td></tr></table>"
        result = ing.merge_headings([chunk("# Rates"), chunk(table, "c1")])
        self.assertEqual([p["text"] for p in result], ["# Rates\n\n" + table])
        self.assertEqual(len(ing.merge_headings([chunk("# Rates"), chunk("Text")])), 2)

    def test_repeated_header_order_and_metadata(self):
        header = '<thead><tr><th colspan="2">Rates</th></tr><tr><th>Year</th><th>%</th></tr></thead>'
        rows = [f"<tr><td>{year}</td><td>(1.2)</td></tr>" for year in range(1950, 2026)]
        parts = ing.split_oversized_chunks([chunk("# Rates\n<table>" + header +
                                                  "<tbody>" + "".join(rows) + "</tbody></table>")])
        self.assertGreater(len(parts), 1)
        self.assertEqual(len({p["id"] for p in parts}), len(parts))
        actual = []
        for index, p in enumerate(parts):
            self.assertEqual(p["text"].count(header), 1)
            self.assertIn("# Rates", p["text"])
            self.assertEqual(p["text"].startswith(ing.TABLE_CONTINUED), index > 0)
            self.assertEqual(p["metadata"]["table_ids"], ["t0"])
            actual.extend(re.findall(r"<tr>.*?</tr>", p["text"].split("<tbody>")[1]))
        self.assertEqual(actual, rows)

    def test_first_row_fallback_and_surrounding_text(self):
        head = "<tr><th>Balance</th></tr>"
        text = "Intro\n<table>" + head + "<tr><td>0</td></tr>" * 40 + "</table>\nNotes"
        parts = ing.split_text(text, 60)
        self.assertEqual((parts[0], parts[-1]), ("Intro", "Notes"))
        self.assertGreater(len(parts), 3)
        for part in parts[1:-1]:
            self.assertIn("<thead>" + head + "</thead>", part)


class Embeddings(unittest.TestCase):
    def test_parallel_batches_preserve_mapping_and_prefix(self):
        items = [chunk(str(i), str(i)) for i in range(11)]
        vectors = {"search_document: " + str(i): [float(i), 1.] for i in range(11)}
        with patch.object(ing, "embedding", side_effect=vectors.__getitem__) as embed, \
                redirect_stdout(io.StringIO()):
            result = ing.embed_chunks(items, max_workers=2)
        self.assertEqual(embed.call_count, len(items))
        self.assertEqual([p["embedding"] for p in result], list(vectors.values()))

    def test_embedding_failure_propagates(self):
        with patch.object(ing, "embedding", side_effect=TimeoutError), self.assertRaises(TimeoutError):
            ing.embed_chunks([chunk("example")])


class HybridIngestion(unittest.TestCase):
    def test_economic_indicators_keep_first_and_nested_sections(self):
        with pymupdf.open(REPORT) as doc:
            ing._repair_fonts(doc, ing.SBP_SHA256)
            page9, _ = ing._native_candidate(doc[8])
            page10, _ = ing._native_candidate(doc[9])
        self.assertEqual((len(page9.rows), len(page10.rows)), (41, 35))
        self.assertEqual([r.section for r in page9.rows[:6]], ["Economic Growth"] * 6)
        self.assertEqual([r.section for r in page9.rows[-5:]], ["External Sector → Foreign Trade 3"] * 5)
        self.assertEqual([r.section for r in page10.rows[:5]], ["Balance of Payments"] * 5)
        self.assertEqual(page10.rows[5].section, "Foreign Exchange Reserves")

    def test_report_font_repair_preserves_verified_symbols(self):
        samples = {
            9: "PIBs \u2013 Weighted",
            10: "\u2026 Not available",
            23: "\u0394NFA",
            67: "Banks\u2019 Liabilities",
            76: "\u201cGross disbursements",
            81: "\u2211 (Rate * Amount) \u00f7 \u2211 (Amount)",
            102: "\u03b1 :IMF SAF Loan",
        }
        with pymupdf.open(REPORT) as doc:
            ing._repair_fonts(doc, ing.SBP_SHA256)
            for page, expected in samples.items():
                with self.subTest(page=page):
                    self.assertIn(expected, " ".join(doc[page - 1].get_text().split()))

    def test_rate_rows_keep_period_and_header_after_splitting(self):
        with pymupdf.open(REPORT) as doc:
            ing._repair_fonts(doc, ing.SBP_SHA256)
            for page, count, first_month in [(80, 64, "Jun-25"), (81, 32, "Oct-24")]:
                table, markup = ing._native_candidate(doc[page - 1])
                parts = ing.split_oversized_chunks([chunk("# " + table.title + "\n" + markup)])
                self.assertIn(first_month, parts[0]["text"])
                self.assertEqual(sum(p["text"].count("<tr><td>") for p in parts), count)
                for part in parts:
                    self.assertIn("Gross Disbursements", part["text"])
                    self.assertIn("Excluding Zero Markup", part["text"])
                    self.assertIn("Including Inter FIs", part["text"])
                    self.assertLessEqual(ing.count_tokens(ing.PREFIX + part["text"]), ing.MAX_TOKENS)

    def test_mixed_directory_stays_with_layout_parser(self):
        with pymupdf.open(REPORT) as doc:
            ing._repair_fonts(doc, ing.SBP_SHA256)
            self.assertIsNone(ing._native_candidate(doc[85]))

    def test_replacement_requires_all_values_including_repeats(self):
        original = "<tr><td>4,966*</td><td>17</td><td>17</td></tr>"
        self.assertFalse(ing._covers_values(original, "<td>4,966*</td><td>17</td>"))
        self.assertFalse(ing._covers_values(original, original.replace("*", "")))
        self.assertTrue(ing._covers_values(original, original))


class TemporaryStore(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = directory.name
        self.client = chromadb.PersistentClient(path=self.path)
        self.addCleanup(self.client.close)
        # Reuse one real client so Windows releases handles before cleanup.
        factory = patch.object(ing.chromadb, "PersistentClient", return_value=self.client)
        factory.start()
        self.addCleanup(factory.stop)

    def save(self, items):
        with redirect_stdout(io.StringIO()):
            ing.save_to_chroma(items, path=self.path, batch_size=1)
        return self.client.get_collection(ing.CHROMA_COLLECTION)


class Storage(TemporaryStore):
    def test_embedding_reuse_requires_exact_text_prefix_and_build(self):
        model = "model@build"
        stored = []
        for i, (text, identity, prefix) in enumerate([
            ("same", model, ing.PREFIX),
            ("different build", "model@old-build", ing.PREFIX),
            ("different prefix", model, "old prefix"),
            ("unverified legacy", None, None),
        ]):
            item = dict(chunk(text, f"old{i}"), embedding=[1., 0.])
            if identity:
                item["metadata"].update(embedding_model=identity, embedding_prefix=prefix)
            stored.append(item)
        collection = self.save(stored)
        items = [
            chunk(text, f"new{i}")
            for i, text in enumerate(["same", "same ", "different build", "different prefix",
                                      "unverified legacy", "same "])
        ]
        with patch.object(ing, "embedding", return_value=[0., 1.]) as embed, \
                redirect_stdout(io.StringIO()):
            ing.embed_chunks(items, collection=collection, model_identity=model)
        self.assertCountEqual(
            [call.args[0] for call in embed.call_args_list],
            [ing.PREFIX + item["text"] for item in items[1:-1]],
        )
        self.assertEqual(items[0]["embedding"], [1., 0.])
        self.assertEqual(items[-1]["embedding"], [0., 1.])
        collection = self.save(items)
        self.assertEqual(collection.count(), len(items))
        self.assertEqual(collection.get(ids=["new0"])["metadatas"][0]["embedding_model"], model)

    def test_unverified_write_clears_previous_model_identity(self):
        item = chunk("same")
        item["metadata"].update(embedding_model="model@build", embedding_prefix=ing.PREFIX)
        collection = self.save([dict(item, embedding=[1., 0.])])
        with patch.object(ing, "embedding", return_value=[0., 1.]), redirect_stdout(io.StringIO()):
            ing.embed_chunks([item], collection=collection)
        self.assertEqual(self.save([item]).get()["metadatas"][0]["embedding_model"], "")

    def test_replacement_is_scoped_to_source(self):
        self.save([dict(chunk("other", "b1", "b.pdf"), embedding=[1., 0.]),
                   dict(chunk("old", "a1", "a.pdf"), embedding=[1., 0.])])
        replacement = chunk("new", "a2", str(Path("a.pdf").resolve()))
        replacement["metadata"]["document_id"] = "new-format"
        collection = self.save([dict(replacement, embedding=[1., 0.])])
        self.assertCountEqual(collection.get()["documents"], ["new", "other"])

    def test_failed_upsert_keeps_previous_records(self):
        collection = self.save([dict(chunk("old"), embedding=[1., 0.])])
        with patch.object(self.client, "get_or_create_collection", return_value=collection), \
                patch.object(collection, "upsert", side_effect=RuntimeError("write failed")), \
                self.assertRaisesRegex(RuntimeError, "write failed"):
            self.save([dict(chunk("replacement", "c1"), embedding=[1., 0.])])
        self.assertEqual(collection.get()["documents"], ["old"])

    def test_batch_upsert_and_metadata_round_trip(self):
        items = [dict(chunk(str(i), f"c{i}"), embedding=[1., float(i)]) for i in range(3)]
        self.save(items)
        items[1]["text"] = "updated"
        collection = self.save(items)
        self.assertEqual(collection.count(), 3)
        hit = collection.get(ids=["c1"], include=["documents", "metadatas", "embeddings"])
        self.assertEqual(hit["documents"], ["updated"])
        self.assertEqual(hit["metadatas"][0]["table_ids"], ["t0"])
        self.assertNotIn("section_path", hit["metadatas"][0])
        self.assertEqual(len(hit["embeddings"][0]), 2)
        for value in hit["embeddings"][0]:
            self.assertAlmostEqual(value, 1., places=6)


class ReservesFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            raw = report_page(directory, 121, "reserves.pdf")
        cls.parts = [p for p in ing.split_oversized_chunks(ing.merge_headings(raw))
                     if "<table" in p["text"]]


class ReportTable(ReservesFixture):
    def test_reserves_header_and_june_values(self):
        self.assertGreater(len(self.parts), 1)
        for part in self.parts:
            self.assertIn("9.8 Gold and Foreign Exchange Reserves", part["text"])
            self.assertIn("Million US Dollars", part["text"])
            self.assertIn("<thead>", part["text"])
            self.assertTrue(part["metadata"]["table_ids"])
        rows = re.findall(r"<tr.*?>(.*?)</tr>", "\n".join(p["text"] for p in self.parts), re.S)
        june = [row for row in rows if "6,844" in row and "Jun" in row]
        self.assertEqual(len(june), 1)
        self.assertIn("14,639", june[0])
