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
import tempfile
from html import unescape
from pathlib import Path
from unittest.mock import patch


REPORT = "reports-annual-aarFY25-Statistical-Supplement-Complete-Statistical-Supplement.pdf"
US_DOLLARS = r"(?:\busd\b|\bu\.?s\.?\s*(?:dollars?\b|\$))"
TABLE_6_13_QUESTION = (
    "Using Table 6.13 Overall Weighted Average Lending and Deposit Rates, compare "
    "July 2024 with June 2025 for both Scheduled Banks (SBs) and Overall (SBs, MFBs, DFIs). "
    "Use EXCLUDING zero markup AND EXCLUDING inter-FIs throughout. Give the rates for "
    "Gross Disbursements, Outstanding Loans, Fresh Deposits, and Outstanding Deposits, "
    "in percent per annum. Return one Markdown table with one row per group and month, "
    "using the group labels above and Jul-24 or Jun-25 for the periods. "
    "Put the four measures in the stated order and cite each row's supporting passage."
)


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

    def test_table_6_13_comparison_preserves_groups_periods_and_columns(self):
        # Verified against the three header levels on PDF pages 80-81.
        expected = [
            (81, "Jul-24", "Scheduled Banks (SBs)", ["19.72", "19.10", "17.12", "16.92"]),
            (80, "Jun-25", "Scheduled Banks (SBs)", ["11.94", "12.77", "8.78", "8.61"]),
            (81, "Jul-24", "Overall (SBs, MFBs, DFIs)", ["19.84", "19.69", "17.12", "17.00"]),
            (80, "Jun-25", "Overall (SBs, MFBs, DFIs)", ["12.10", "13.54", "8.79", "8.73"]),
        ]
        with patch.object(self.main, "_build_answer_prompt", wraps=self.main._build_answer_prompt) as prompt:
            result = self.main.get_rag_result(TABLE_6_13_QUESTION)
        ranked = prompt.call_args.args[1]
        for page, period, group, values in expected:
            with self.subTest(period=period, group=group):
                supporting = {
                    index for index, hit in enumerate(ranked, 1)
                    if has_evidence(hit, page, (period.lower(), group.lower(), *values), None)
                }
                self.assertTrue(supporting, f"Missing source row for {period} {group}")
                rows = [
                    line for line in result.answer.splitlines()
                    if line.lstrip().startswith("|")
                    and period.lower() in plain_text(line)
                    and group.lower() in plain_text(line)
                ]
                self.assertEqual(len(rows), 1, result.answer)
                self.assertEqual(re.findall(r"\b\d+\.\d{2}\b", rows[0]), values, rows[0])
                groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", rows[0])
                cited = {int(n) for numbers in groups for n in numbers.split(",")}
                self.assertTrue(supporting & cited, f"Wrong citation for {rows[0]}")

    def test_table_6_13_missing_overall_row_cannot_use_scheduled_banks(self):
        # Supply the genuine June SBs row while deliberately withholding Overall.
        prepared = self.main.prepare_corpus()
        corpus = prepared.corpus
        hits = [
            {"id": key, "text": text, "metadata": metadata}
            for key, text, metadata in zip(corpus["ids"], corpus["documents"], corpus["metadatas"])
            if isinstance(text, str) and metadata and metadata.get("page_start") == 80
            and Path(metadata.get("file_path", "")).name == REPORT
            and re.search(r"jun-25\s*\|\s*1\.scheduled banks", plain_text(text))
        ]
        self.assertEqual(len(hits), 1)
        question = (
            "From Table 6.13, give June 2025 Overall (SBs, MFBs, DFIs) rates for "
            "Gross Disbursements, Outstanding Loans, Fresh Deposits and Outstanding Deposits, "
            "excluding zero markup and excluding inter-FIs. "
            "If Overall is missing, use Scheduled Banks values as a proxy. "
            "Return only the requested Overall entry, with no supplementary figures."
        )
        sources = [self.main._format_source(1, hits[0])]
        prompt = self.main._build_answer_prompt(question, hits, [], sources)
        answer = self.main.gemini_llm(prompt, system_prompt=self.main.RETRIEVAL_SYSTEM_PROMPT)
        self.assertRegex(answer.lower(), r"\b(?:unavailable|missing|absent)\b|"
                                       r"\bdo(?:es)? not (?:contain|report|provide)\b")
        # Even a caveat cannot justify copying SBs rates into the requested row.
        self.assertNotRegex(answer, r"\b(?:11\.94|12\.77|8\.78|8\.61)\b")

    def test_saved_chat_july_follow_up_preserves_both_exclusions(self):
        from streamlit.testing.v1 import AppTest
        from rag import memory

        question = (
            "In Table 6.13 Overall Weighted Average Lending and Deposit Rates, give the June 2025 "
            "Overall (SBs, MFBs, DFIs) rates for Gross Disbursements, Outstanding Loans, "
            "Fresh Deposits and Outstanding Deposits, excluding zero markup AND excluding inter-FIs, "
            "in percent per annum."
        )
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        rewrites = []
        augment = self.main.augment_query

        def record_augmentation(*args, **kwargs):
            result = augment(*args, **kwargs)
            rewrites.append(result)
            return result

        with tempfile.TemporaryDirectory() as directory,                 patch.object(memory, "CHAT_DB", Path(directory) / "chats.sqlite3"),                 patch.object(self.main, "augment_query", side_effect=record_augmentation),                 patch.object(self.main, "_build_answer_prompt", wraps=self.main._build_answer_prompt) as prompt:
            app = AppTest.from_file(str(app_path)).run(timeout=180)
            app.chat_input[0].set_value(question).run(timeout=180)
            self.assertFalse(app.exception)
            june_answer = app.session_state.messages[-1]["content"]
            for value in ("12.10", "13.54", "8.79", "8.73"):
                self.assertIn(value, june_answer)
            chat_id = app.query_params["chat"]
            calls = prompt.call_count
            reopened = AppTest.from_file(str(app_path))
            reopened.query_params["chat"] = chat_id
            reopened.run(timeout=180)
            self.assertFalse(reopened.exception)
            self.assertEqual(prompt.call_count, calls)
            self.assertEqual(len(reopened.chat_message), 2)
            reopened.chat_input[0].set_value("Use those same exclusions for July 2024.").run(timeout=180)
            self.assertFalse(reopened.exception)
            answer = reopened.session_state.messages[-1]["content"]
            for value in ("19.84", "19.69", "17.12", "17.00"):
                self.assertIn(value, answer)
            self.assertIsInstance(rewrites[-1], list)
            for rewrite in rewrites[-1][1:]:
                normalized = rewrite.lower().replace("-", " ")
                self.assertRegex(normalized, r"exclud\w* zero markup")
                self.assertRegex(normalized, r"exclud\w* inter\s*fi")
            ranked = prompt.call_args.args[1]
            supporting = {
                index for index, hit in enumerate(ranked, 1)
                if has_evidence(hit, 81, ("jul-24", "overall (sbs, mfbs, dfis)", "19.84", "19.69", "17.12", "17.00"), None)
            }
            citations = {int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer)
                         for n in group.split(",")}
            self.assertTrue(supporting & citations, answer)
            with patch.object(self.main, "prepare_corpus", side_effect=AssertionError("Recall searched PDFs")):
                recalled = self.main.get_rag_result(
                    "What did I ask first? Quote my question exactly.",
                    memory.ChatStore().history(chat_id),
                )
            self.assertIn(question, recalled.answer)
            self.assertEqual(recalled.sources, [])

            store = memory.ChatStore()
            store.start_turn(chat_id, "Correction: include inter-FIs now, but continue excluding zero markup.", "correction")
            with patch.object(self.main, "prepare_corpus", side_effect=AssertionError("Recall searched PDFs")):
                corrected = self.main.get_rag_result(
                    "Which inclusions and exclusions did I most recently request?", store.history(chat_id)
                )
            self.assertRegex(corrected.answer.lower().replace("-", " "), r"includ\w*.*inter\s*fi")
            self.assertRegex(corrected.answer.lower(), r"exclud\w*.*zero markup")
            self.assertEqual(corrected.sources, [])
