# CARLTON FL — code and simulation

This archive contains the **simulator**, **training code**, and **paper source** used in:

> **CARLTON FL: Federated Deep Reinforcement Learning for Distributed Channel Allocation in Cognitive Interference Networks**  
> Tomer Baziza Paz, Yaniv Cohen, and Kobi Cohen

It is a self-contained snapshot of the repository. Unzip it, install the Python dependencies, and you can run the federated training loop, the centralized CARLTON (CTDE) baseline, the wireless environment, and the paper evaluation scripts.

---

## What is in this folder

```
CARLTON_FL/
├── README.md                          ← you are here
├── requirements.txt
│
├── main_v3.py                         ← FedAvg / FedProx training (paper method)
├── main_centralized.py                ← CTDE / CARLTON baseline
├── test_federated_run.py              ← 2-round FedAvg sanity check
├── test_fedprox_run.py                ← 2-round FedProx sanity check
├── test_persistent_replay.py          ← private per-client replay check
│
├── BuildingBlocks/                    ← multi-agent episode loop + aggregation
│   ├── Coordinator.py                 ← rewards, turns, private replay
│   ├── Agent.py                       ← network-manager API
│   ├── Worker.py                      ← one-scenario wrapper
│   └── TrainBlock.py                  ← FedAvg + centralized CTDE trainer
│
├── DeepMellow_Single_agent/           ← PyTorch DeepMellow Q-network
│   ├── DeepMellow_no_epsilon.py       ← QResNet, mellowmax, FedProx proximal term
│   └── ReplayMemory.py                ← circular experience buffer
│
├── SimulationEnvironments/            ← wireless DCA simulator
│   ├── Pythonic_Environment.py        ← SINR, QV, step / reset
│   ├── Egli.py                        ← Egli path loss + spectral attenuation
│   ├── Env_Utiles.py                  ← dBm / Watt helpers
│   └── test_env.py                    ← environment smoke test
│
├── Utils/                             ← scenarios, state shaping, metrics
├── scenarios_for_test/                ← CSV layouts for fixed evaluation maps
├── experiments/                       ← paper figures and campaign scripts
└── paper/                             ← LaTeX source, bibliography, figures
    ├── paper_frl_carlton.tex
    ├── refs.bib
    ├── IEEEtran.cls
    └── figs/
```

---

## Paper → code map

| Paper | Code |
|-------|------|
| Wireless scenario, Egli path loss, ICI | `SimulationEnvironments/Pythonic_Environment.py`, `Egli.py` |
| Quality vector **QV** from SINR | `Net.create_sensed_vector` |
| State = CBR ∥ QV | `Utils/utils.py` → `modify_obs_add_channnel_2b` |
| Personal + social reward | `BuildingBlocks/Coordinator.py` |
| DeepMellow / mellowmax / QResNet | `DeepMellow_Single_agent/DeepMellow_no_epsilon.py` |
| Private persistent replay (no global buffer) | `main_v3.py` + `Coordinator.py` |
| FedAvg | `BuildingBlocks/TrainBlock.py` → `federated_averaging` |
| FedProx (μ proximal term) | `DeepMellow.learn(..., fedprox_mu=μ)` via `main_v3.py` |
| CTDE baseline (CARLTON) | `main_centralized.py` |
| Fig. 4 throughput vs round | `experiments/plot_throughput_curve.py` |
| Fig. 5 local-steps *E* sweep | `experiments/plot_e_sweep.py` |
| Figs. 6–7 composite CQ | `experiments/eval_paper_fig15.py` |

---

## Requirements

- Python 3.10 or newer
- CPU is enough for the sanity checks; a GPU helps for 1000-round training

```bash
python -m pip install -r requirements.txt
```

On Windows you can use `py -3` instead of `python`.

---

## Quick start

Run these from the **root of this folder** (the directory that contains `main_v3.py`).

### 1. Environment only (~a few seconds)

```bash
python SimulationEnvironments/test_env.py
```

### 2. Federated sanity check (~30–60 s)

```bash
python test_federated_run.py
```

Expected last line: `Federated sanity check passed.`

### 3. FedProx sanity check

```bash
python test_fedprox_run.py
```

Expected last line: `FedProx sanity check passed.`

### 4. Short federated training (FedAvg)

```bash
python -c "from main_v3 import run_federated_training; run_federated_training(communication_rounds=20, local_train_steps=10, min_nets=2, max_nets=7, run_name='fedavg_demo', save_dir='Train_weights_frl/demo')"
```

### 5. Short federated training (FedProx)

Same call with `fedprox_mu=0.01` (the paper setting):

```python
from main_v3 import run_federated_training

history, weights = run_federated_training(
    communication_rounds=20,
    local_train_steps=10,
    fedprox_mu=0.01,
    rho=1.0,
    min_nets=2,
    max_nets=7,
    run_name="fedprox_demo",
    save_dir="Train_weights_frl/fedprox_demo",
    seed=0,
)
```

### 6. Centralized CTDE baseline (CARLTON)

```bash
python main_centralized.py --help
```

---

## Paper training settings

These match the experimental section of the manuscript. Full 1000-round / 30-seed campaigns take many hours.

| Parameter | Value | Where |
|-----------|-------|--------|
| Channels *K* | 10 | `Coordinator.NUM_OF_CHANNELS`, `main_v3` |
| Training support *N* | 2…7 | `min_nets`, `max_nets` |
| Communication rounds *B* | 1000 | `communication_rounds` |
| Local steps *E* | 10 | `local_train_steps` |
| FedProx μ | 0.01 | `fedprox_mu` |
| Personal-reward weight ρ (federated) | 1.0 | `rho` |
| ρ (CTDE / paper CARLTON) | 0.7 | `Coordinator.RHO`, centralized runs |
| Neighbor radius Γ | 500 m | social-welfare reward |
| Batch size | 32 | `batch_size` |
| Discount γ | 0.9 | DeepMellow |
| MellowMax ω | 0.02 | `mellowmax_constant` |
| Network | 3 × 128, LeakyReLU 0.2 | `QResNet` |

Multi-seed campaign used in the paper:

```bash
python experiments/run_main_comparison_multiseed.py --help
```

In-sample vs out-of-sample composite CQ (Figs. 6–7):

```bash
python experiments/eval_paper_fig15.py --study-dir <path-to-trained-study>
```

---

## Compiling the paper

The LaTeX source lives under `paper/`. Compiler: **pdfLaTeX** + **BibTeX**.

```bash
cd paper
pdflatex paper_frl_carlton.tex
bibtex paper_frl_carlton
pdflatex paper_frl_carlton.tex
pdflatex paper_frl_carlton.tex
```

`refs.bib` is the bibliography. Citation numbers follow IEEE first-appearance order and are regenerated by BibTeX, so you do not reorder the `.bib` file by hand.

Figures included by the manuscript are under `paper/figs/`.

---

## Simulator in one paragraph

Each **network** is a set of users plus a **network manager** (the RL agent). Users share a band split into *K* overlapping channels. Path loss follows the **Egli** model; adjacent channels leak energy through a spectral attenuation table. At every turn a manager picks a channel; the environment returns a quality vector **QV** derived from per-user SINR. The manager’s state is the binary encoding of its current channel concatenated with **QV**. Training in this archive is **federated**: each client keeps a private replay buffer and uploads **weights only**. The CTDE baseline instead merges experience into a global replay memory.

```
round t
  server broadcasts global weights
  each network manager plays one scenario (decentralized execution)
  each client does E local DeepMellow steps on its private buffer
  clients upload parameters
  server applies FedAvg  (or FedProx during the local steps)
```

---

## Citation

If you use this code, please cite the CARLTON FL manuscript and the original CARLTON paper:

```
Y. Cohen, T. Gafni, R. Greenberg, and K. Cohen,
“SINR-aware deep reinforcement learning for distributed dynamic channel
allocation in cognitive interference networks,”
IEEE Trans. Wireless Commun., vol. 24, no. 1, pp. 228–243, Jan. 2025.
```

---

## Troubleshooting

| Issue | What to do |
|-------|------------|
| `python` not found on Windows | Use `py -3` |
| `ModuleNotFoundError: torch` | `python -m pip install -r requirements.txt` |
| Import errors for `BuildingBlocks` | Run commands from this folder’s root |
| First run is slow | Normal: PyTorch + SciPy import, then the first random scenario |
| CUDA | Used automatically when `torch.cuda.is_available()` |
