"""Run the slow full-report extraction audit without embeddings or persistence."""

import re
from collections import Counter

from tests.test_ingestion import REPORT, ing


def data_rows(chunks):
    rows = Counter()
    for chunk in chunks:
        for row in re.findall(r"<tr\b.*?</tr>", chunk["text"], re.I | re.S):
            if re.search(r"<td\b", row, re.I):
                rows[row] += 1
    return rows


def audit(raw):
    before = data_rows(raw)
    merged = ing.merge_headings(raw)
    parts = ing.split_oversized_chunks(merged)
    after = data_rows(parts)
    sizes = [ing.count_tokens(ing.PREFIX + p["text"]) for p in parts]
    continued = [p["text"] for p in parts if ing.TABLE_CONTINUED in p["text"]]
    print(f"Extracted {len(raw)}, merged {len(merged)}, final {len(parts)}")
    print(f"Unique chunk IDs {len({p['id'] for p in parts})}")
    print(f"Data rows {before.total()}, missing {(before-after).total()}, extra {(after-before).total()}")
    print(f"Continuations with <thead> {sum('<thead' in s for s in continued)}/{len(continued)}")
    print(f"Over {ing.MAX_TOKENS} estimated tokens including prefix {sum(n > ing.MAX_TOKENS for n in sizes)}")
    print(f"Largest estimate {max(sizes)}")
    print("First parts with header cells in body", sum(
        p["id"].endswith("#0") and "<th>" in p["text"].partition("<tbody>")[2]
        for p in parts
    ))


if __name__ == "__main__":
    audit(ing.chunk_pdf(str(REPORT)))
