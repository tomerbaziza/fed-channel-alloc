"""Sync the paper source, bibliography and campaign figures into the Overleaf package."""

import shutil
from pathlib import Path

DOCS = Path(__file__).parent
OVERLEAF = DOCS / "overleaf_carlton_fl"
FIGURES = (
    "e_sweep",
    "fig13_composite_vs_n",
    "fig15_composite_bars",
    "throughput_vs_round",
)

shutil.copy2(DOCS / "paper_frl_carlton.tex", OVERLEAF / "main.tex")
shutil.copy2(DOCS / "refs.bib", OVERLEAF / "refs.bib")
(OVERLEAF / "submitted").mkdir(exist_ok=True)
shutil.copy2(
    DOCS / "submitted" / "Ba_Co_Co_JSAC_Agentic_AI.pdf",
    OVERLEAF / "submitted" / "Ba_Co_Co_JSAC_Agentic_AI.pdf",
)
for stem in FIGURES:
    for ext in (".pdf", ".png"):
        shutil.copy2(
            DOCS / "figs" / "campaign" / f"{stem}{ext}",
            OVERLEAF / "figs" / "campaign" / f"{stem}{ext}",
        )

zip_path = DOCS / "overleaf_carlton_fl.zip"
zip_path.unlink(missing_ok=True)
# Archive into a temp name first: make_archive(base="overleaf_carlton_fl") would
# collide with the package folder of the same name.
tmp_base = DOCS / "_overleaf_zip_tmp"
shutil.make_archive(str(tmp_base), "zip", root_dir=OVERLEAF)
Path(str(tmp_base) + ".zip").replace(zip_path)
print("synced main.tex, refs.bib and", len(FIGURES), "figures; rebuilt", zip_path.name)
