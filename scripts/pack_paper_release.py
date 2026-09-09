"""Build a zip of the paper source plus the simulation / training code.

Usage (from the repository root):

    py -3 scripts/pack_paper_release.py

Writes:

    dist/CARLTON_FL_code_and_simulation.zip
"""

from __future__ import annotations

import shutil
import sys
from datetime import date
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

REPO = Path(__file__).resolve().parents[1]
STAGING_NAME = "CARLTON_FL"
OUT_DIR = REPO / "dist"
ZIP_NAME = "CARLTON_FL_code_and_simulation.zip"

FILE_GLOBS = [
    "requirements.txt",
    "main_v3.py",
    "main_centralized.py",
    "test_federated_run.py",
    "test_fedprox_run.py",
    "test_fedprox_mu_zero.py",
    "test_persistent_replay.py",
    "BuildingBlocks/*.py",
    "DeepMellow_Single_agent/DeepMellow_no_epsilon.py",
    "DeepMellow_Single_agent/ReplayMemory.py",
    "SimulationEnvironments/Pythonic_Environment.py",
    "SimulationEnvironments/Egli.py",
    "SimulationEnvironments/Env_Utiles.py",
    "SimulationEnvironments/test_env.py",
    "Utils/*.py",
    "scenarios_for_test/*/Locations.csv",
    "experiments/*.py",
    "experiments/jobs/*.py",
    "paper_reference/*.md",
    "docs/paper_frl_carlton.tex",
    "docs/refs.bib",
    "docs/overleaf_carlton_fl/IEEEtran.cls",
    "docs/overleaf_carlton_fl/README.md",
    "docs/figs/scenario_illustration.pdf",
    "docs/figs/scenario_illustration.png",
    "docs/figs/campaign/throughput_vs_round.pdf",
    "docs/figs/campaign/throughput_vs_round.png",
    "docs/figs/campaign/e_sweep.pdf",
    "docs/figs/campaign/e_sweep.png",
    "docs/figs/campaign/fig15_composite_bars.pdf",
    "docs/figs/campaign/fig15_composite_bars.png",
    "docs/figs/campaign/fig13_composite_vs_n.pdf",
    "docs/figs/campaign/fig13_composite_vs_n.png",
]

RENAME = {
    Path("docs/paper_frl_carlton.tex"): Path("paper/paper_frl_carlton.tex"),
    Path("docs/refs.bib"): Path("paper/refs.bib"),
    Path("docs/overleaf_carlton_fl/IEEEtran.cls"): Path("paper/IEEEtran.cls"),
    Path("docs/overleaf_carlton_fl/README.md"): Path("paper/OVERLEAF.md"),
    Path("docs/figs/scenario_illustration.pdf"): Path("paper/figs/scenario_illustration.pdf"),
    Path("docs/figs/scenario_illustration.png"): Path("paper/figs/scenario_illustration.png"),
    Path("docs/figs/campaign/throughput_vs_round.pdf"): Path("paper/figs/campaign/throughput_vs_round.pdf"),
    Path("docs/figs/campaign/throughput_vs_round.png"): Path("paper/figs/campaign/throughput_vs_round.png"),
    Path("docs/figs/campaign/e_sweep.pdf"): Path("paper/figs/campaign/e_sweep.pdf"),
    Path("docs/figs/campaign/e_sweep.png"): Path("paper/figs/campaign/e_sweep.png"),
    Path("docs/figs/campaign/fig15_composite_bars.pdf"): Path("paper/figs/campaign/fig15_composite_bars.pdf"),
    Path("docs/figs/campaign/fig15_composite_bars.png"): Path("paper/figs/campaign/fig15_composite_bars.png"),
    Path("docs/figs/campaign/fig13_composite_vs_n.pdf"): Path("paper/figs/campaign/fig13_composite_vs_n.pdf"),
    Path("docs/figs/campaign/fig13_composite_vs_n.png"): Path("paper/figs/campaign/fig13_composite_vs_n.png"),
}


def collect_files() -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    seen: set[Path] = set()
    for pattern in FILE_GLOBS:
        for src in sorted(REPO.glob(pattern)):
            if not src.is_file():
                continue
            rel = src.relative_to(REPO)
            if rel in seen:
                continue
            dest = RENAME.get(rel, rel)
            pairs.append((src, dest))
            seen.add(rel)
    return pairs


def main() -> int:
    pairs = collect_files()
    if not pairs:
        print("no files matched; abort", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = OUT_DIR / ZIP_NAME
    if zip_path.exists():
        zip_path.unlink()

    readme = (REPO / "scripts" / "CODE_RELEASE_README.md").read_bytes()
    n_files = 0
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr(f"{STAGING_NAME}/README.md", readme)
        n_files += 1
        zf.writestr(
            f"{STAGING_NAME}/RELEASE.txt",
            f"Packed from fed-channel-alloc on {date.today().isoformat()}\n",
        )
        n_files += 1
        for src, dest in pairs:
            zf.write(src, f"{STAGING_NAME}/{dest.as_posix()}")
            n_files += 1

    size_mb = zip_path.stat().st_size / 1e6
    print(f"wrote {zip_path}")
    print(f"  {n_files} files, {size_mb:.2f} MB")
    print("  top-level folder inside the zip:", STAGING_NAME)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
