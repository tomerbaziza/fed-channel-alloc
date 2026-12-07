"""Compare the locally built paper PDF against the submitted JSAC PDF.

The LaTeX source in paper_frl_carlton.tex is a re-typeset mirror of the
submitted manuscript, so line breaks and hyphenation may differ. The check
therefore normalizes both texts to a lower-case word sequence (joining words
hyphenated across lines) and reports:

  * page count of both PDFs,
  * number of references detected in each bibliography,
  * word-level similarity ratio (difflib),
  * the differing passages, so they can be inspected and fixed.

Exit code 0 when the page count and reference count match and the similarity is
at least THRESHOLD; 1 otherwise.
"""

from __future__ import annotations

import difflib
import re
import sys
from pathlib import Path

import fitz

DOCS = Path(__file__).resolve().parent
SUBMITTED = DOCS / "submitted" / "Ba_Co_Co_JSAC_Agentic_AI.pdf"
BUILT = DOCS / "paper_submission.pdf"
THRESHOLD = 0.97


def _words(path: Path) -> tuple[int, list[str], int]:
    doc = fitz.open(path)
    text = "\n".join(page.get_text("text") for page in doc)
    refs = len(set(re.findall(r"^\[(\d{1,2})\]", text, flags=re.M)))
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    words = re.findall(r"[a-z0-9]+", text.lower())
    return doc.page_count, words, refs


def main() -> int:
    for p in (SUBMITTED, BUILT):
        if not p.is_file():
            print(f"missing PDF: {p}", file=sys.stderr)
            return 2

    s_pages, s_words, s_refs = _words(SUBMITTED)
    b_pages, b_words, b_refs = _words(BUILT)
    matcher = difflib.SequenceMatcher(None, s_words, b_words, autojunk=False)
    ratio = matcher.ratio()

    print(f"pages       submitted={s_pages}  built={b_pages}")
    print(f"references  submitted={s_refs}  built={b_refs}")
    print(f"words       submitted={len(s_words)}  built={len(b_words)}")
    print(f"similarity  {ratio:.4f}  (threshold {THRESHOLD})")

    shown = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        a = " ".join(s_words[i1:i2])
        b = " ".join(b_words[j1:j2])
        if len(a) + len(b) < 4:
            continue
        print(f"  [{tag}] submitted: {a[:110]!r}")
        print(f"          built:     {b[:110]!r}")
        shown += 1
        if shown >= 40:
            print("  ... (truncated)")
            break

    ok = s_pages == b_pages and s_refs == b_refs and ratio >= THRESHOLD
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
