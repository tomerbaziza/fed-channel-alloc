# FASCIA — Overleaf package

LaTeX source of the manuscript **"Federated Agentic AI for Interference-Aware
Adaptive Spectrum Coordination"** as submitted to the IEEE JSAC call for papers
on *Agentic AI for Intelligent Networks*.

Upload this folder/zip to Overleaf (New Project → Upload Project).

## Compile
1. Set **main.tex** as Main document.
2. Compiler: **pdfLaTeX**, bibliography: **BibTeX** (Overleaf runs it automatically).
3. Recompile twice so the citation numbers settle (51 references, IEEE order of first citation).

## Contents
| Item | File |
|------|------|
| Manuscript source | `main.tex` |
| Bibliography | `refs.bib` (51 manuscript references + extra thesis references; only cited entries are printed) |
| Fig. 1, Fig. 2 | TikZ inside `main.tex` |
| Fig. 3 (user rate vs round) | `figs/campaign/throughput_vs_round.pdf` |
| Fig. 4 (local-steps sweep) | `figs/campaign/e_sweep.pdf` |
| Fig. 5 (in/out-of-sample bars) | `figs/campaign/fig15_composite_bars.pdf` |
| Fig. 6 (CQ vs number of networks) | `figs/campaign/fig13_composite_vs_n.pdf` |
| Submitted PDF (reference only) | `submitted/Ba_Co_Co_JSAC_Agentic_AI.pdf` |

The source reproduces the submitted PDF (13 pages, word-level similarity ≥ 0.99,
checked with `docs/_compare_to_submitted.py`).
