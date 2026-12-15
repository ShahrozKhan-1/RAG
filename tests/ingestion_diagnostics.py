"""Regression checks for ingestion defects found in the original audit."""

import re
import tempfile
import unittest

from tests import test_ingestion as base


class Reserves(base.ReservesFixture):
    def june_chunk(self):
        return next(p["text"] for p in self.parts if "6,844" in p["text"] and "Jun" in p["text"])

    def test_june_has_detailed_column_label(self):
        text = re.sub(r"<[^>]+>", " ", self.june_chunk())
        self.assertTrue(re.search(r"Total\s+SBP\s+Reserves", text, re.I),
                        "June values lack the Total SBP Reserves label")

    def test_june_has_calendar_year(self):
        self.assertTrue(re.search(r"\b2025\b", self.june_chunk()),
                        "June has lost the calendar year carried by January")


class ChunkIntegrity(unittest.TestCase):
    def test_final_size_includes_title_and_markup(self):
        text = "# Monthly statements of commercial bank deposits\n<table><thead><tr><th>Month</th>"
        text += "<th>Amount</th></tr></thead><tbody>"
        text += "<tr><td>Feb</td><td>1,200</td></tr>" * 100 + "</tbody></table>"
        parts = base.ing.split_oversized_chunks([base.chunk(text)])
        largest = max(base.ing.count_tokens(base.ing.PREFIX + p["text"]) for p in parts)
        self.assertLessEqual(largest, base.ing.MAX_TOKENS)

    def test_short_heading_does_not_absorb_unrelated_prose(self):
        intro = "# Summary\n\nDeposits grew in FY25."
        parts = base.ing.merge_headings([base.chunk(intro), base.chunk("<table></table>", "c1")])
        self.assertEqual(parts[0]["text"], intro)

    def test_merged_heading_updates_token_count(self):
        parts = base.ing.merge_headings([base.chunk("# Bank deposits"),
                                        base.chunk("<table></table>", "c1")])
        part = base.ing.split_oversized_chunks(parts)[0]
        self.assertEqual(part["metadata"]["token_count"], base.ing.count_tokens(part["text"]))


class Reindexing(base.TemporaryStore):
    def test_replacing_document_retires_obsolete_parts(self):
        original = [dict(base.chunk("old", key), embedding=[1., 0.])
                    for key in ("c0#0", "c0#1")]
        self.save(original)
        collection = self.save([dict(base.chunk("new", "c0"), embedding=[0., 1.])])
        self.assertEqual(collection.get()["documents"], ["new"])


class DocumentIsolation(base.TemporaryStore):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            cls.first = base.report_page(directory, 121, "reserves.pdf")
            cls.second = base.report_page(directory, 120, "other.pdf")

    def test_two_pdfs_keep_all_records(self):
        batches = []
        for raw in (self.first, self.second):
            parts = base.ing.split_oversized_chunks(base.ing.merge_headings(raw))
            batches.append([dict(p, embedding=[1., 0.]) for p in parts])
        self.save(batches[0])
        collection = self.save(batches[1])
        self.assertEqual(collection.count(), sum(map(len, batches)))

    def test_table_ids_do_not_link_unrelated_pdfs(self):
        def table_ids(items):
            return {key for p in items for key in p["metadata"].get("table_ids") or []}

        first, second = table_ids(self.first), table_ids(self.second)
        self.assertTrue(first and second, "Both PDF fixtures must contain a table")
        self.assertFalse(first & second, "Unrelated tables share IDs across PDFs")
