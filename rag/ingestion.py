from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest, sha256
from html import escape
from itertools import batched
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from urllib.parse import urlsplit

import chromadb
import pymupdf
import pymupdf4llm

from .config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    EMBEDDING_API_URL,
    EMBEDDING_MODEL_NAME,
    embedding,
    get_chroma_client,
    get_vector_store,
)


MAX_TOKENS = 400
PREFIX = "search_document: "
TABLE_CONTINUED = "[Table Continued]"


def count_tokens(text: str) -> int:
    return (len(text) + 3) // 4


_MONTHS = {
    name: number
    for number, full in enumerate(
        "january february march april may june july august september october november december".split()
    )
    for name in (full, full[:3])
}


def _period_context(rows: list[str]) -> list[str]:
    """Carry explicit year labels across consecutive months, without editing cells."""
    contexts = []
    year = previous = None
    for row in rows:
        cell = re.search(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row, re.I | re.S)
        label = re.sub(r"<[^>]+>", " ", cell[1]).strip() if cell else ""
        match = re.fullmatch(r"(?:(\d{4})\s+)?([a-z]+)", label.lower())
        context = ""
        if match and match[2] in _MONTHS:
            month = _MONTHS[match[2]]
            if match[1]:
                year = match[1]
            elif year and month == previous + 1:
                context = f"Year: {year}\n"
            else:
                year = None
            previous = month
        else:
            year = previous = None
        contexts.append(context)
    return contexts


def _split_html_table(table_html: str, budget: int, title: str = "") -> list[str]:
    """Pack whole rows using the size of the exact rendered chunk."""
    opening = re.match(r"<table\b[^>]*>", table_html, re.I)
    thead = re.search(r"<thead\b[^>]*>.*?</thead>", table_html, re.I | re.S)
    header = thead[0] if thead else ""
    body = table_html.replace(header, "", 1) if header else table_html
    rows = re.findall(r"<tr\b[^>]*>.*?</tr>", body, re.I | re.S)
    # PyMuPDF may emit several leading header rows without wrapping them
    # in thead, or wrap just the top level.
    n = 0
    for row in rows:
        if re.search(r"<td\b", row, re.I) or not re.search(r"<th\b", row, re.I):
            break
        n += 1
    if n:
        extra = "".join(rows[:n])
        if header:
            header = header[:-len("</thead>")] + extra + "</thead>"
        else:
            header = f"<thead>{extra}</thead>"
        rows = rows[n:]
    caption = f"{title}\n" if title else ""
    if not rows or not opening:
        return [caption + table_html]

    contexts = _period_context(rows)
    chunks = []
    start = 0
    while start < len(rows):
        marker = TABLE_CONTINUED + "\n" if chunks else ""
        prefix = f"{marker}{caption}{contexts[start]}{opening[0]}\n{header}\n<tbody>\n"
        suffix = "\n</tbody>\n</table>"
        # Never truncate a financial row even if it alone exceeds the target.
        end = start + 1
        length = len(prefix) + len(rows[start]) + len(suffix)
        while end < len(rows):
            length += 1 + len(rows[end])
            if length > budget * 4:
                break
            end += 1
        chunks.append(prefix + "\n".join(rows[start:end]) + suffix)
        start = end
    return chunks


def _split_html_tables(text: str, budget: int) -> list[str]:
    """Split text around HTML tables and preserve table titles."""
    table_pattern = re.compile(
        r"<table.*?>.*?</table>",
        re.DOTALL | re.IGNORECASE,
    )
    chunks: list[str] = []
    text_position = 0

    for table_match in table_pattern.finditer(text):
        preceding_text = text[text_position:table_match.start()].strip()
        table_html = table_match.group(0)
        table_title = ""

        if preceding_text:
            preceding_lines = preceding_text.splitlines()
            last_line = preceding_lines[-1].strip()
            is_heading = last_line.startswith("#") or re.search(
                r"^<h\d>",
                last_line,
                re.IGNORECASE,
            )
            names_table_or_figure = re.search(
                r"(?i)\b(table|figure)\b",
                last_line,
            )
            if is_heading or names_table_or_figure:
                table_title = preceding_lines.pop()
                preceding_text = "\n".join(preceding_lines).strip()

        if preceding_text:
            chunks.extend(_split_paragraphs(preceding_text, budget))

        complete = f"{table_title}\n{table_html}" if table_title else table_html
        if count_tokens(complete) <= budget:
            chunks.append(complete)
        else:
            chunks.extend(_split_html_table(table_html, budget, table_title))

        text_position = table_match.end()

    trailing_text = text[text_position:].strip()
    if trailing_text:
        chunks.extend(_split_paragraphs(trailing_text, budget))

    return chunks


def split_text(text: str, budget: int) -> list[str]:
    if count_tokens(text) <= budget:
        return [text]

    contains_html_table = re.search(r"<table", text, re.IGNORECASE)
    if contains_html_table:
        return _split_html_tables(text, budget)

    return _split_paragraphs(text, budget)


def _split_long_paragraph(paragraph: str, max_characters: int) -> list[str]:
    chunks: list[str] = []
    while len(paragraph) > max_characters:
        split_position = max_characters
        while split_position > 0 and not paragraph[split_position].isspace():
            split_position -= 1
        if split_position == 0:
            split_position = max_characters

        chunks.append(paragraph[:split_position].rstrip())
        paragraph = paragraph[split_position:].lstrip()

    if paragraph:
        chunks.append(paragraph)
    return chunks


def _split_paragraphs(text: str, budget: int) -> list[str]:
    chunks: list[str] = []
    current_paragraphs: list[str] = []

    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if current_paragraphs and count_tokens("\n\n".join([*current_paragraphs, paragraph])) > budget:
            chunks.append("\n\n".join(current_paragraphs))
            current_paragraphs = []
        if count_tokens(paragraph) > budget:
            chunks.extend(_split_long_paragraph(paragraph, budget * 4))
        else:
            current_paragraphs.append(paragraph)

    if current_paragraphs:
        chunks.append("\n\n".join(current_paragraphs))
    return chunks


def merge_headings(chunks: list[dict]) -> list[dict]:
    """Merge only a standalone title immediately followed by a table."""
    merged = []
    for chunk in chunks:
        if merged and re.match(r"\s*<table\b", chunk["text"], re.I):
            heading = merged[-1]["text"].strip()
            if len(heading) < 150 and re.fullmatch(
                r"#{1,6}[ \t]+[^\r\n]+|<h([1-6])\b[^>]*>[^\r\n]+</h\1>", heading, re.I
            ):
                merged.pop()
                text = heading + "\n\n" + chunk["text"]
                metadata = {**chunk["metadata"], "token_count": count_tokens(text)}
                chunk = {**chunk, "text": text, "metadata": metadata}
        merged.append(chunk)
    return merged


def split_oversized_chunks(chunks: list[dict]) -> list[dict]:
    token_budget = MAX_TOKENS - count_tokens(PREFIX)
    split_chunks: list[dict] = []

    for chunk in chunks:
        text = chunk["text"]
        if count_tokens(text) <= token_budget:
            split_chunks.append(chunk)
            continue

        for part_index, text_part in enumerate(split_text(text, token_budget)):
            split_chunks.append({
                **chunk,
                "id": f"{chunk['id']}#{part_index}",
                "text": text_part,
                "metadata": {**chunk["metadata"], "token_count": count_tokens(text_part)},
            })

    return split_chunks


# Only this source has been checked for the CID + 29 encoding. A font name
# alone is not evidence of a particular character map.
SBP_SHA256 = "fba65a158ee3197ad975f286e6a9fba7bfdafc249e9e2634e9c12583811a08e4"
# The extra entries map the printed summation, ellipsis, dash, quotation
# marks, apostrophe, division sign, and Greek letters alpha and delta.
_CMAP = b"""/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /SBPAscii def /CMapType 2 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfrange
<0003> <0061> <0020>
endbfrange
9 beginbfchar
<0099> <2211>
<00AB> <2026>
<00B1> <2013>
<00B3> <201C>
<00B4> <201D>
<00B6> <2019>
<00B7> <00F7>
<012E> <03B1>
<01FB> <0394>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end end"""

VALUE = re.compile(r"(?:[-–—…]|\.{2,3}|n\.a\.|[(-]?\d[\d,]*(?:\.\d+)?\)?%?\*{0,3})", re.I)
_PERIOD = re.compile(r"(?:[A-Za-z]{3}[- ]\d{2,4}|FY\d{2,4}|\d{4}|Q[1-4]\s*FY\d{2,4})", re.I)
_TITLE = re.compile(r"^(?:Table\s+)?\d{1,2}\.\d{1,2}\s+[A-Za-z]", re.I)


@dataclass
class Row:
    label: str
    period: str
    section: str
    values: list[str]


@dataclass
class Table:
    title: str
    unit: str
    levels: list[list[tuple[str, int]]]
    rows: list[Row]


@dataclass
class Word:
    left: float
    right: float
    y: float
    height: float
    text: str
    vertical: bool = False

    @property
    def x(self):
        return (self.left + self.right) / 2


def _repair_fonts(doc, digest):
    """Install a temporary ToUnicode map on the private document handle."""
    if digest != SBP_SHA256:
        return
    refs = {
        ref
        for page in doc
        for ref, _, kind, name, _, encoding in page.get_fonts()
        if kind == "Type0" and encoding == "Identity-H"
        and name.split("+")[-1] in {"TimesNewRomanPSMT", "TimesNewRomanPS-BoldMT"}
        and doc.xref_get_key(ref, "ToUnicode")[0] == "null"
    }
    if not refs:
        return
    cmap = doc.get_new_xref()
    doc.update_object(cmap, "<<>>")
    doc.update_stream(cmap, _CMAP)
    for ref in refs:
        doc.xref_set_key(ref, "ToUnicode", f"{cmap} 0 R")


def _lines(page):
    tp = page.get_textpage()
    vertical = [
        line
        for block in tp.extractDICT()["blocks"]
        for line in block.get("lines", [])
        if abs(line["dir"][1]) > 0.9
    ]
    # WORDS and DICT can number clipped blocks differently. Match by position.
    boxes = [pymupdf.Rect(line["bbox"]) for line in vertical]
    # Ignore sub-point duplicate text layers in generated PDFs.
    words = [
        Word(x0, x1, (y0 + y1) / 2, y1 - y0, text)
        for x0, y0, x1, y1, text, *_ in tp.extractWORDS()
        if text.strip() and y1 - y0 >= 1
        and not any(box.y0 <= (y0+y1)/2 <= box.y1 and box.x0 <= (x0+x1)/2 <= box.x1
                    for box in boxes)
    ]
    for line in vertical:
        x0, y0, x1, y1 = line["bbox"]
        text = "".join(s["text"] for s in line["spans"]).strip()
        if text and x1 - x0 >= 1:
            words.append(Word(x0, x1, (y0 + y1) / 2, x1 - x0, text, True))
    lines = []
    for word in sorted(words, key=lambda w: w.y):
        if not lines or word.y - lines[-1][0].y > min(4, word.height * 0.44):
            lines.append([])
        lines[-1].append(word)
    for line in lines:
        line.sort(key=lambda w: w.left)
    return lines


def _text(words):
    return " ".join(w.text for w in words)


def _groups(words):
    """Join words within a header label using the horizontal whitespace."""
    groups = []
    for w in words:
        if not groups or w.left - groups[-1][-1].right > w.height * 0.48:
            groups.append([])
        groups[-1].append(w)
    return groups


def _headers(lines, anchors, left):
    """Expand centered parent groups over regular child columns."""
    if any(word.vertical and word.x >= left for line in lines for word in line):
        return None

    spans = []
    column_count = len(anchors)
    spacing = (anchors[-1] - anchors[0]) / (column_count - 1)
    for line in lines:
        groups = _groups([word for word in line if word.x >= left and not word.vertical])
        if not groups:
            continue
        group_count = len(groups)
        if column_count % group_count or (group_count == 1 and len(_text(line)) <= 1):
            return None

        span = column_count // group_count
        tolerance = spacing * (0.32 if group_count == 1 else max(0.75, span / 12))
        for index, group in enumerate(groups):
            start = index * span
            center = (group[0].left + group[-1].right) / 2
            if abs(center - median(anchors[start:start + span])) >= tolerance:
                return None

        labels = [_text(group) for group in groups]
        # Consecutive lines with the same spans are wrapped header labels.
        if spans and len(spans[-1]) == group_count:
            labels = [f"{previous} {label}" for (previous, _), label in zip(spans[-1], labels)]
            spans.pop()
        spans.append([(label, span) for label in labels])

    paths = [
        " ".join(level[column // level[0][1]][0] for level in spans)
        for column in range(column_count)
    ]
    return spans if len(set(paths)) == column_count else None


def _row_values(line, anchors, left, step):
    """Assign numeric words to columns and flag ambiguous or unplaced text."""
    values = [""] * len(anchors)
    has_unplaced_text = False
    for word in line:
        if word.x < left:
            continue
        if not VALUE.fullmatch(word.text):
            has_unplaced_text = True
            continue
        pos = min(range(len(anchors)), key=lambda i: abs(anchors[i] - word.x))
        if values[pos] or abs(anchors[pos] - word.x) > step * 0.55:
            has_unplaced_text = True
        else:
            values[pos] = word.text
    return values, has_unplaced_text


def _table(lines, width):
    # Infer the repeated numeric grid from the body, not from a specific page
    # number, known column count or vocabulary.
    candidates = []
    for index, line in enumerate(lines):
        cells = [w for w in line if w.x > width * 0.18 and VALUE.fullmatch(w.text)]
        if index < 10 and sum(bool(re.fullmatch(r"(?:19|20)\d\d[PR]?", w.text))
                              for w in cells) >= max(2, len(cells) - 2):
            continue
        if len(line) > len(cells) * 1.6 and sum(
            w.text.isalpha() and w.x > width / 2 for w in line
        ) >= 2:
            continue
        if len(cells) >= 2 and cells[-1].x - cells[0].x > width * 0.08:
            candidates.append((index, cells))
    if len(candidates) < 2:
        return None
    n, _ = Counter(len(cells) for _, cells in candidates).most_common(1)[0]
    regular = [cells for _, cells in candidates if len(cells) == n]
    anchors = [median(w.x for w in column) for column in zip(*regular)]
    step = median(b - a for a, b in zip(anchors, anchors[1:]))
    first = next(i for i, cells in candidates if len(cells) >= max(2, n * 0.65))
    # Some reports print a row of column reference numbers below the headings.
    references = [w.text for w in lines[first] if w.text.isdigit()]
    data_start = first
    if len(references) >= 4 and list(map(int, references)) == list(range(1, len(references)+1)):
        data_start += 1
        if len(lines[first]) == n:
            anchors = [w.x for w in lines[first]]
    left = anchors[0] - 0.52 * step
    title = _text(lines[0]) if _TITLE.match(_text(lines[0])) else ""
    before = lines[int(bool(title)):first]
    if title and before and before[0][0].height >= lines[0][0].height * .95:
        if len(_groups(before[0])) == 1 and not _text(before[0]).startswith("("):
            title += " " + _text(before.pop(0))
    units = [line for line in before if re.search(
        r"rupees|dollars|per annum|million|billion|thousand|percent", _text(line), re.I
    ) and len(_groups(line)) == 1]

    def period_line(line):
        return _PERIOD.fullmatch(_text(line)) and (
            line[0].x < left or abs(line[0].x-width/2) < width * .1
        )

    header = [line for line in before if line not in units and not period_line(line)]
    spans = _headers(header, anchors, left)
    if not spans:
        return None
    period = ""
    sections = []
    # The first section can sit between the column headers and the first
    # financial row. Ignore left-side text above the last column header.
    last_header = next((line for line in reversed(header) if line[-1].x >= left), None)
    section_start = lines.index(last_header) + 1 if last_header else data_start
    year = previous_month = None
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    rows = []
    for index, line in enumerate(lines):
        text = _text(line)
        if period_line(line):
            period = text
            year = previous_month = None
            continue
        if index < data_start and (
            index < section_start or line not in header or line[-1].x >= left
        ):
            continue
        if re.search(r"\b(?:Sources?|Notes?)\s*[:.]", text, re.I):
            break
        values, has_unplaced_text = _row_values(line, anchors, left, step)
        if not any(values):
            if line[-1].x < left:
                indent = line[0].left
                # Small alignment differences still represent the same level.
                while sections and indent <= sections[-1][0] + 2:
                    sections.pop()
                sections.append((indent, text))
            continue
        label = _text(w for w in line if w.x < left)
        if has_unplaced_text or not all(values) or not label:
            return None

        date = re.match(r"^(\d{1,2}-[A-Za-z]{3}-\d{2,4})\b", label)
        if date:
            period = date[1]
        month = re.fullmatch(r"(?:(\d{4}) )?([A-Za-z]{3})", label)
        row_period = period
        if month and month[2] in months:
            number = months.index(month[2])
            if month[1]:
                year = month[1]
            elif previous_month is None or number != previous_month + 1:
                year = None
            if year:
                row_period = f"{year} {month[2]}"
            previous_month = number
        else:
            year = previous_month = None
        section = " → ".join(label for _, label in sections)
        rows.append(Row(label, row_period, section, values))
    if len(rows) < 2:
        return None
    return Table(title, " ".join(map(_text, units)), spans, rows)


def _native_html(table: Table) -> str:
    """Keep row context and repeat the full column hierarchy when splitting."""
    headers = []
    for level in table.levels:
        cells = []
        for text, span in level:
            attr = f' colspan="{span}"' if span > 1 else ""
            cells.append(f"<th{attr}>{escape(text)}</th>")
        label = table.unit if not headers else ""
        headers.append(f"<tr><th>{escape(label)}</th>{''.join(cells)}</tr>")
    rows = []
    for row in table.rows:
        context = [row.section, row.period, row.label]
        label = " | ".join(dict.fromkeys(x for x in context if x))
        cells = "".join(f"<td>{escape(value)}</td>" for value in row.values)
        rows.append(f"<tr><td>{escape(label)}</td>{cells}</tr>")
    return f"<table><thead>{''.join(headers)}</thead><tbody>{''.join(rows)}</tbody></table>"


@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr import RapidOCR

    return RapidOCR(params={"Det.max_candidates": 3000})


def _recognize(image):
    result = _ocr_engine()(image)
    if result.boxes is None or result.txts is None or result.scores is None:
        return []
    return list(zip(result.boxes, result.txts, result.scores))


def _layout_chunks(doc, max_tokens, ocr_pages):
    """Use the layout parser's selective OCR decision and preserve readable text."""
    def fallback(page, dpi, language, keep_ocr_text):
        from pymupdf4llm.ocr.exec_ocr_interface import exec_ocr_full

        ocr_pages.add(page.number + 1)
        exec_ocr_full(page, _recognize, dpi=dpi, language=language, keep_ocr_text=keep_ocr_text)

    return pymupdf4llm.to_chunks(
        doc, max_tokens=max_tokens,
        table_output="html", table_mode="preserve",
        respect_section_starts=True, header_footer_mode="exclude",
        write_images=False, embed_images=False, ocr_function=fallback,
    )


_TABLE_HTML = re.compile(r"<table\b[^>]*>.*?</table>", re.I | re.S)


def _native_candidate(page):
    """Only promote one complete numeric grid with unambiguous column paths."""
    lines = _lines(page)
    if not lines or page.rotation:
        return None
    if sum(bool(_TITLE.match(_text(line))) for line in lines) >= 5:
        return None
    start = next((i for i, line in enumerate(lines[:3]) if _TITLE.match(_text(line))), 0)
    table = _table(lines[start:], page.rect.width)
    if not table:
        return None
    rendered = _native_html(table)
    if re.search(r"[\x00-\x1f\ufffd]", rendered):
        return None
    return table, rendered


def _covers_values(original, replacement):
    """Decline a replacement if it would drop any standalone numerical cells."""
    def values(source):
        cells = re.findall(r"<td\b[^>]*>(.*?)</td>", source, re.I | re.S)
        return Counter(c.strip() for c in cells if VALUE.fullmatch(c.strip()))

    return not (values(original) - values(replacement))


def _replace_grid(text, match, table, replacement):
    before = text[:match.start()]
    # The layout parser can classify a full page as a figure and lose its
    # caption. Keep the figure references and restore the native title.
    if table.title and re.fullmatch(r"(?:\s*\[Figure [^\]]+\]\s*)+", before):
        before = before.rstrip() + "\n\n# " + table.title + "\n"
    return before + replacement + text[match.end():]


def chunk_pdf(pdf_path: str, max_tokens: int = 350) -> list[dict]:
    pdf_file = Path(pdf_path)
    if not pdf_file.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_file}")

    document_id = sha256(os.fsencode(os.path.normcase(str(pdf_file.resolve())))).hexdigest()
    ocr_pages = set()
    candidates = {}
    with pymupdf.open(pdf_file) as doc:
        with pdf_file.open("rb") as source:
            _repair_fonts(doc, file_digest(source, "sha256").hexdigest())
        for page in doc:
            candidate = _native_candidate(page)
            if candidate:
                candidates[page.number + 1] = candidate
        chunks = list(_layout_chunks(doc, max_tokens, ocr_pages))

    # Use the layout parser's document order, page boundaries, headings and
    # stable table references. Replace only the table, never surrounding prose.
    counts = Counter(
        c.metadata.page_start for c in chunks for _ in _TABLE_HTML.finditer(c.text)
    )
    output = []
    for chunk in chunks:
        meta = chunk.metadata
        page = meta.page_start
        text = chunk.text
        used_ocr = any(p in ocr_pages for p in range(page, meta.page_end + 1))
        method = "rapidocr" if used_ocr else "pymupdf4llm"
        match = _TABLE_HTML.search(text)
        if (match and not used_ocr and page == meta.page_end
                and counts[page] == 1 and page in candidates):
            table, replacement = candidates[page]
            if _covers_values(match[0], replacement):
                text = _replace_grid(text, match, table, replacement)
                method = "native"

        output.append({
            "id": f"{document_id}:{chunk.id}",
            "text": text,
            "metadata": {
                "page_start": page,
                "page_end": meta.page_end,
                "section_path": meta.section_path,
                "types": meta.types,
                "token_count": count_tokens(text),
                "document_id": document_id,
                "table_ids": [f"{document_id}:{key}" for key in meta.table_ids or []],
                "file_path": str(pdf_file),
                "extraction_method": method,
            },
        })
    return output


def _local_model_identity() -> str | None:
    """Identify the installed Docker model behind the local embedding endpoint."""
    endpoint = urlsplit(EMBEDDING_API_URL or "")
    if not EMBEDDING_MODEL_NAME or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
        return None
    if endpoint.path.rstrip("/") != "/engines/llama.cpp/v1/embeddings":
        return None
    try:
        result = subprocess.run(
            ["docker", "model", "inspect", EMBEDDING_MODEL_NAME],
            capture_output=True, text=True, check=True, timeout=10,
        )
        model_id = json.loads(result.stdout).get("id", "")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if not isinstance(model_id, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", model_id):
        return None
    return f"{EMBEDDING_MODEL_NAME}@{model_id}"


def embed_chunks(
    chunks: list[dict], max_workers: int = 10, *, collection=None, model_identity=None
) -> list[dict]:
    """Reuse a vector only for the same document text, prefix and model build."""
    if not chunks:
        return chunks

    pending: dict[str, list[dict]] = {}
    for chunk in chunks:
        pending.setdefault(chunk["text"], []).append(chunk)
        # Write an empty model instead of omitting it, so an upsert clears any
        # old model identity when the current build cannot be verified.
        chunk["metadata"].update(embedding_model=model_identity or "", embedding_prefix=PREFIX)

    reused = 0
    if collection is not None and model_identity:
        existing = collection.get(
            where={"$and": [
                {"embedding_model": model_identity},
                {"embedding_prefix": PREFIX},
            ]},
            include=["documents", "embeddings"],
        )
        if existing["embeddings"] is not None:
            for text, vector in zip(existing["documents"], existing["embeddings"]):
                matches = pending.pop(text, [])
                for chunk in matches:
                    chunk["embedding"] = list(vector)
                reused += len(matches)
        print(f"Reused embeddings for {reused}/{len(chunks)} chunks")

    batch_size = max_workers * 2
    texts = list(pending)
    completed_chunks = reused

    if texts:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for batch in batched(texts, batch_size):
                futures = {
                    executor.submit(embedding, PREFIX + text): text
                    for text in batch
                }
                for future in as_completed(futures):
                    vector = future.result()
                    matches = pending[futures[future]]
                    for chunk in matches:
                        chunk["embedding"] = vector
                    completed_chunks += len(matches)
                    print(f"Processed {completed_chunks}/{len(chunks)} chunks")

    return chunks


def _clean_metadata(metadata: dict) -> dict:
    return {
        key: value
        for key, value in metadata.items()
        if value not in (None, [])
        and isinstance(value, (str, int, float, bool, list))
    }


def save_to_chroma(
    chunks: list[dict],
    path: str | Path = CHROMA_DIR,
    batch_size: int = 500,
) -> None:
    """Upsert complete document snapshots, then retire their obsolete parts."""
    if not chunks:
        return
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    incoming = {chunk["id"] for chunk in chunks}
    if len(incoming) != len(chunks):
        raise ValueError("Duplicate chunk IDs in ingestion batch")
    if Path(path).resolve() == CHROMA_DIR:
        chroma_client = get_chroma_client()
        collection = get_vector_store()
    else:
        chroma_client = chromadb.PersistentClient(path=str(path))
        collection = chroma_client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
    batch_size = min(batch_size, chroma_client.get_max_batch_size())

    # Match legacy records by file path too, including project-relative paths.
    obsolete = set()
    sources = {
        (chunk["metadata"].get("file_path"), chunk["metadata"].get("document_id"))
        for chunk in chunks
    }
    for source, document_id in sources:
        if not source:
            continue
        resolved = Path(source).resolve()
        aliases = {source, str(resolved), resolved.as_posix()}
        if resolved.is_relative_to(Path.cwd()):
            relative = resolved.relative_to(Path.cwd())
            aliases.update((str(relative), relative.as_posix()))
        where = {"file_path": {"$in": list(aliases)}}
        if document_id:
            where = {"$or": [{"document_id": document_id}, where]}
        previous = collection.get(where=where, include=[])
        obsolete.update(set(previous["ids"]) - incoming)

    saved_count = 0
    for batch in batched(chunks, batch_size):
        collection.upsert(
            ids=[chunk["id"] for chunk in batch],
            documents=[chunk["text"] for chunk in batch],
            embeddings=[chunk["embedding"] for chunk in batch],
            metadatas=[
                _clean_metadata(chunk["metadata"])
                for chunk in batch
            ],
        )
        saved_count += len(batch)
        print(f"Saved {saved_count}/{len(chunks)} chunks")

    # A failed upsert must never trigger deletion of the previous snapshot.
    stale_ids = sorted(obsolete)
    for batch in batched(stale_ids, batch_size):
        collection.delete(ids=list(batch))

    print(
        f"Saved {len(chunks)} chunks to {Path(path).resolve()}. "
        f"Total in DB: {collection.count()}"
    )


if __name__ == "__main__":
    pdf_path = input("Enter PDF path: ").strip().strip('"')

    print("Extracting PDF...")
    chunks = chunk_pdf(pdf_path)
    print(f"Created {len(chunks)} chunks.")

    print("Merging isolated headings with tables...")
    chunks = merge_headings(chunks)

    print(f"Splitting chunks over {MAX_TOKENS} tokens...")
    chunks = split_oversized_chunks(chunks)
    print(f"Now {len(chunks)} chunks.")

    print("Preparing embeddings...")
    model_identity = _local_model_identity()
    if not model_identity:
        print("Could not verify the Docker model build. Generating fresh embeddings.")
    chunks = embed_chunks(chunks, collection=get_vector_store(), model_identity=model_identity)

    print("Saving to ChromaDB...")
    save_to_chroma(chunks)
