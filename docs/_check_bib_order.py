"""Verify that BibTeX numbering follows IEEE first-citation order."""

import re
import sys
from pathlib import Path

aux = Path(__file__).with_name("paper_submission.aux").read_text(encoding="utf-8")

order = []
for group in re.findall(r"\\citation\{([^}]*)\}", aux):
    for key in group.split(","):
        key = key.strip()
        if key and key not in order:
            order.append(key)

num = {k: int(v) for k, v in re.findall(r"\\bibcite\{([^}]+)\}\{(\d+)\}", aux)}

print(f"keys cited: {len(order)}   bibcite entries: {len(num)}")
bad = [(k, num.get(k), i + 1) for i, k in enumerate(order) if num.get(k) != i + 1]
if bad:
    print("MISMATCH (key, assigned, expected):", bad)
    sys.exit(1)
print("numbering == first-citation order for all", len(order), "references")
