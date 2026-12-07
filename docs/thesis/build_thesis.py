"""Build the thesis: English volume, Hebrew parts, and the print volume.

Steps
  1. thesis_en.tex : xelatex -> biber -> xelatex -> xelatex
  2. thesis_he.tex : xelatex x2 (reads build/thesis_en.aux through xr-hyper)
  3. build/thesis_print.pdf : the physical volume in binding order. The English part
     (bound on the left) comes first; the Hebrew part (bound on the right) is
     appended in reverse page order, so that the Hebrew cover is the last page
     and the Hebrew pages read correctly when the volume is turned over. A
     blank page is inserted when needed so that the total page count is even
     (the Hebrew cover then falls on a verso, whose binding edge is on the right).
  4. build/print_map.json : which physical page holds which logical page; used
     by check_compliance.py.

Usage:  py -3 docs/thesis/build_thesis.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"


def _bin(name: str) -> str:
    path = shutil.which(name)
    if path:
        return path
    miktex = Path.home() / "AppData/Local/Programs/MiKTeX/miktex/bin/x64" / f"{name}.exe"
    if miktex.is_file():
        return str(miktex)
    raise FileNotFoundError(name)


def run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, cwd=ROOT, text=True, encoding="utf-8", errors="replace",
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    tail = "\n".join(line for line in proc.stdout.splitlines()[-6:])
    print(f"+ {Path(cmd[0]).name} {' '.join(cmd[1:])[-60:]}\n{tail}")
    if proc.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(cmd)}")


def xelatex(stem: str) -> None:
    run([_bin("xelatex"), "-interaction=nonstopmode", "-halt-on-error",
         f"-output-directory={BUILD}", f"{stem}.tex"])


def build_en() -> Path:
    xelatex("thesis_en")
    run([_bin("biber"), f"--input-directory={BUILD}", f"--output-directory={BUILD}", "thesis_en"])
    xelatex("thesis_en")
    xelatex("thesis_en")
    return BUILD / "thesis_en.pdf"


def build_he() -> Path:
    xelatex("thesis_he")
    xelatex("thesis_he")
    return BUILD / "thesis_he.pdf"


def assemble_print(en_pdf: Path, he_pdf: Path) -> Path:
    en, he = fitz.open(en_pdf), fitz.open(he_pdf)
    vol = fitz.open()
    pages = []
    vol.insert_pdf(en)
    pages += [{"part": "en", "page": i + 1} for i in range(en.page_count)]
    if (en.page_count + he.page_count) % 2:
        w, h = en[0].rect.width, en[0].rect.height
        vol.new_page(width=w, height=h)
        pages.append({"part": "blank", "page": None})
    for i in range(he.page_count - 1, -1, -1):
        vol.insert_pdf(he, from_page=i, to_page=i)
        pages.append({"part": "he", "page": i + 1})
    out = BUILD / "thesis_print.pdf"
    vol.save(out)
    for k, p in enumerate(pages, start=1):
        p["physical"] = k
        # odd physical pages are rectos (spine on the left of the sheet face)
        p["binding"] = "left" if k % 2 else "right"
    (BUILD / "print_map.json").write_text(json.dumps(pages, indent=1), encoding="utf-8")
    print(f"wrote {out.name}: {vol.page_count} pages "
          f"(EN {en.page_count}, HE {he.page_count}, padding {vol.page_count - en.page_count - he.page_count})")
    return out


def publish(src: Path) -> None:
    """Copy a built PDF next to the sources; warn if a viewer locks the target."""
    dst = ROOT / src.name
    try:
        shutil.copy2(src, dst)
    except PermissionError:
        print(f"WARNING: {dst.name} is open in another program and was not updated; "
              f"the current version is {src}")


def main() -> int:
    BUILD.mkdir(exist_ok=True)
    en = build_en()
    he = build_he()
    vol = assemble_print(en, he)
    for pdf in (en, he, vol):
        publish(pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
