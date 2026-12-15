r"""FY25 evidence checks against the configured Gemini, embedding service and index.

From the project root, with the included FY25 supplement indexed:
    $env:RAG_LIVE_TESTS = "1"
    .\.venv\Scripts\python -m unittest -v tests.test_augmentation_live

Each lookup runs once. Subtests locate failures in rewritten search, final
context, or the cited answer. The reference values are transcribed from the PDF.
"""

import os
import re
import unittest
from html import unescape
from pathlib import Path
from unittest.mock import patch


REPORT = "reports-annual-aarFY25-Statistical-Supplement-Complete-Statistical-Supplement.pdf"
US_DOLLARS = r"(?:\busd\b|\bu\.?s\.?\s*(?:dollars?\b|\$))"


def plain_text(html):
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", html)).lower().split())


def has_evidence(hit, page, terms, row_pattern):
    metadata = hit["metadata"]
    if Path(metadata.get("file_path", "")).name != REPORT:
        return False
    if not (metadata["page_start"] <= page <= metadata["page_end"]):
        return False
    text = hit["text"]
    normalized = plain_text(text)
    if not all(term in normalized for term in terms):
        return False
    if row_pattern is None:
        return True
    rows = re.findall(r"<tr\b[^>]*>(.*?)</tr>", text, re.I | re.S)
    return any(re.match(row_pattern, plain_text(row)) for row in rows)


@unittest.skipUnless(os.getenv("RAG_LIVE_TESTS") == "1", "set RAG_LIVE_TESTS=1 for live queries")
class AugmentedEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rag import pipeline as main
        cls.main = main

    def check_lookup(self, question, *, page, terms, answer_patterns, row=None, history=None):
        retrieve = self.main.retrieve
        evidence_by_query = {}

        def record_search(query, **kwargs):
            hits = retrieve(query, **kwargs)
            evidence_by_query[query] = any(has_evidence(h, page, terms, row) for h in hits)
            return hits

        with patch.object(self.main, "retrieve", side_effect=record_search), \
                patch.object(self.main, "_build_answer_prompt",
                             wraps=self.main._build_answer_prompt) as build_prompt:
            result = self.main.get_rag_result(question, history)

        with self.subTest(stage="rewritten search"):
            self.assertTrue(any(found for q, found in evidence_by_query.items() if q != question),
                            f"No expansion retrieved the evidence on PDF page {page}: {evidence_by_query}")

        ranked_hits = build_prompt.call_args.args[1]
        supporting = {i for i, hit in enumerate(ranked_hits, 1) if has_evidence(hit, page, terms, row)}
        with self.subTest(stage="final context"):
            self.assertTrue(supporting, f"Expected passage on PDF page {page} missing after reranking")

        # A source in the References list alone cannot substantiate a claim.
        body = re.split(r"(?im)^[ \t*#]*references\b", result.answer)[0]
        body = re.sub(r"\n\s*\n(?=(?:\*\*)?source:)", "\n", body, flags=re.I)
        paragraphs = re.split(r"\n\s*\n", body.casefold())
        with self.subTest(stage="cited answer"):
            for paragraph in paragraphs:
                if not all(re.search(pattern, paragraph) for pattern in answer_patterns):
                    continue
                groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", paragraph)
                cited = {int(n) for group in groups for n in group.split(",")}
                if supporting & cited:
                    break
            else:
                self.fail(f"Expected claim with a supporting citation {sorted(supporting)}. "
                          f"Received: {result.answer}")

    def test_june_gold_value_from_the_monthly_row(self):
        self.check_lookup(
            "What was the value of gold reserves in June 2025 in Table 9.8, in million US dollars?",
            page=122, terms=("9.8 gold and foreign exchange reserves", "gold*", "2025", "million us dollars"),
            row=r"(?:2025 )?jun(?:e)? 6,844\b",
            answer_patterns=(r"\b6,?844\b", r"\bgold\b", r"\bjun(?:e)?\b", r"\b2025\b",
                             r"\bmillion\b", US_DOLLARS),
        )

    def test_july_follow_up_uses_history_and_cites_the_july_row(self):
        self.check_lookup(
            "And what about July 2024?",
            history=[{"role": "user", "content": "What was the value of gold reserves in June 2025?"},
                     {"role": "assistant", "content": "Gold reserves were 6,844 million US dollars."}],
            page=122, terms=("9.8 gold and foreign exchange reserves", "gold*", "million us dollars"),
            row=r"2024 jul(?:y)? 5,047\b",
            answer_patterns=(r"\b5,?047\b", r"\bgold\b", r"\bjul(?:y)?\b", r"\b2024\b",
                             r"\bmillion\b", US_DOLLARS),
        )

    def test_open_market_us_dollar_offer_in_june_fy25(self):
        self.check_lookup(
            "What was the monthly average open-market US dollar offer rate in June FY25, in PKR per dollar?",
            page=116, terms=("pak rupees per currency unit", "us dollar", "bid offer"),
            row=r"fy25\s*\|\s*jun 283\.5974 285\.2604\b",
            answer_patterns=(r"\b285\.2604\b", r"\b(?:offer|selling)\b", r"\b(pkr|rupees?)\b",
                             r"\bjun(?:e)?\b", r"\b(?:fy\s*25|2025)\b"),
        )

    def test_real_effective_exchange_rate_definition(self):
        self.check_lookup(
            "How does the supplement define the real effective exchange rate?",
            page=154, terms=("real effective exchange rate", "basket of goods", "same currency",
                             "weighted by its share"),
            answer_patterns=(r"\bbasket\b", r"trading partners?", r"(same|common) currency"),
        )

    def test_expansions_preserve_period_qualifiers_and_exclusion(self):
        question = "Compare provisional FY25 and revised FY24 exports excluding petroleum, in million US dollars."
        queries = self.main.augment_query(question)
        self.assertEqual(queries[0], question)
        self.assertEqual(len(queries), 3, queries)
        self.assertEqual(len(set(queries)), 3, queries)
        for q in queries[1:]:
            with self.subTest(rewrite=q):
                for term in ("export", "million"):
                    self.assertIn(term.casefold(), q.casefold())
                for year, qualifier in (("25", "provisional"), ("24", "revised")):
                    period = rf"(?:fy\s*|fiscal year\s+)(?:20)?{year}"
                    self.assertRegex(q.lower(), rf"\b(?:{qualifier}\W+{period}|{period}\W+{qualifier})\b")
                self.assertRegex(q.lower(), r"(exclud\w*\s+petroleum|non[- ]petroleum|without petroleum)")
                self.assertRegex(q.lower(), r"(us\s*dollars?|usd\b|us\s*\$)")

    def test_missing_period_is_reported_as_unavailable(self):
        result = self.main.get_rag_result(
            "Does Table 9.8 report gold reserves for June 2035? Answer only for that date."
        )
        headline = result.answer.strip().split("\n\n", 1)[0].casefold()
        self.assertRegex(headline, r"^\W*no\b|\b(?:unavailable|absent|missing)\b|"
                                   r"\b(?:not|doesn't|doesn’t) (?:report|contain|include|cover|"
                                   r"provide|present|available|found|given|listed|shown)")
        # A number presented as the missing period's reserve value contradicts the refusal.
        self.assertNotRegex(headline, r"\b\d[\d,.]*\s*(?:million|billion)\b")
