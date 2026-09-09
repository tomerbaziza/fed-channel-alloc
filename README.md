# CARLTON FL

**Federated deep reinforcement learning for distributed dynamic channel allocation** in cognitive interference networks.

Each network manager senses local SINR, keeps a **private replay buffer**, and uploads **model weights only**. A server aggregates with **FedAvg** or **FedProx**. Execution stays fully decentralized.

<p align="center">
  <img src="docs/figs/campaign/fig15_composite_bars.png" width="72%" alt="In-sample vs out-of-sample composite channel quality">
</p>

<p align="center"><sub>In-sample (N ≤ 7) vs out-of-sample (N > 7) composite channel quality. CTDE is the centralized CARLTON baseline; FA / FP are the federated methods in this repository.</sub></p>

---

## The paper

> **CARLTON FL: Federated Deep Reinforcement Learning for Distributed Channel Allocation in Cognitive Interference Networks**  
> Tomer Baziza Paz, Yaniv Cohen, and Kobi Cohen

This repo is the code behind that manuscript: the **wireless simulator**, the **DeepMellow** learner, **federated** and **CTDE** training loops, and the scripts that produced the figures.

It extends [CARLTON](https://doi.org/10.1109/TWC.2024.3489410) (*IEEE Trans. Wireless Commun.*, 2025). CARLTON trains with a **shared replay memory** (centralized training, decentralized execution). CARLTON FL removes that: raw sensing data never leave the network that produced them.

| | CARLTON (CTDE) | **CARLTON FL** (this repo) |
|--|----------------|----------------------------|
| Execution | Distributed, no messages | Same |
| Training memory | Global replay of all QVs | **Private** per-client replay |
| What is shared | Raw experience | **Weights only** |
| Aggregation | One central learner | **FedAvg** / **FedProx** |

LaTeX source: [`docs/paper_frl_carlton.tex`](docs/paper_frl_carlton.tex) · bibliography: [`docs/refs.bib`](docs/refs.bib) · Overleaf zip: [`docs/overleaf_carlton_fl.zip`](docs/overleaf_carlton_fl.zip)

---

## What you can do here

1. **Run the simulator** — overlapping networks, Egli path loss, inter-carrier interference, SINR → quality vector.
2. **Train federated agents** — FedAvg (`fedprox_mu=0`) or FedProx (`fedprox_mu=0.01`).
3. **Train the CTDE baseline** — original CARLTON loop with a global replay buffer.
4. **Reproduce the paper figures** — throughput, *E*-sweep, in/out-of-sample bars, CQ vs *N*.

```mermaid
flowchart LR
  subgraph env [Simulator]
    E[Egli path loss]
    I[ICI / overlapping channels]
    S[SINR → QV]
    E --> I --> S
  end
  subgraph clients [Network managers]
    M1[Private replay 1]
    M2[Private replay 2]
    Mn[Private replay N]
    Q[DeepMellow QResNet]
    M1 --> Q
    M2 --> Q
    Mn --> Q
  end
  subgraph server [Server]
    A[FedAvg / FedProx]
  end
  S --> clients
  Q -->|weights only| A
  A -->|broadcast| Q
```

---

## Repository map

```
fed-channel-alloc/
├── main_v3.py                      FedAvg / FedProx entry point
├── main_centralized.py             CTDE / CARLTON baseline
├── test_federated_run.py           2-round sanity check
├── BuildingBlocks/                 Episode loop, rewards, FedAvg
├── DeepMellow_Single_agent/        PyTorch DeepMellow + replay
├── SimulationEnvironments/         Wireless env (SINR, Egli, QV)
├── Utils/                          State shaping, random maps, metrics
├── scenarios_for_test/             Fixed CSV layouts
├── experiments/                    Paper campaigns and plots
└── docs/                           Manuscript, figures, Overleaf package
```

### Paper → file

| Paper piece | File |
|-------------|------|
| Scenario, Egli, ICI, SINR, QV | [`SimulationEnvironments/Pythonic_Environment.py`](SimulationEnvironments/Pythonic_Environment.py), [`Egli.py`](SimulationEnvironments/Egli.py) |
| State = CBR ∥ QV | [`Utils/utils.py`](Utils/utils.py) |
| Personal / social reward | [`BuildingBlocks/Coordinator.py`](BuildingBlocks/Coordinator.py) |
| QResNet, mellowmax, FedProx term | [`DeepMellow_Single_agent/DeepMellow_no_epsilon.py`](DeepMellow_Single_agent/DeepMellow_no_epsilon.py) |
| FedAvg | [`BuildingBlocks/TrainBlock.py`](BuildingBlocks/TrainBlock.py) |
| Federated training | [`main_v3.py`](main_v3.py) |
| CTDE baseline | [`main_centralized.py`](main_centralized.py) |
| Figs. 6–7 | [`experiments/eval_paper_fig15.py`](experiments/eval_paper_fig15.py) |
| Fig. 4 | [`experiments/plot_throughput_curve.py`](experiments/plot_throughput_curve.py) |
| Fig. 5 | [`experiments/plot_e_sweep.py`](experiments/plot_e_sweep.py) |

---

## Install

Python 3.10+ recommended.

```bash
git clone https://github.com/tomerbaziza/fed-channel-alloc.git
cd fed-channel-alloc
python -m pip install -r requirements.txt
```

On Windows: `py -3 -m pip install -r requirements.txt`.

Dependencies: `numpy`, `torch`, `matplotlib`, `scipy`, `pandas`.

---

## Run

All commands assume the **repository root**.

### Sanity checks (about a minute)

```bash
python test_federated_run.py      # FedAvg, 2 rounds
python test_fedprox_run.py        # FedProx, 2 rounds
python SimulationEnvironments/test_env.py
```

You should see `Federated sanity check passed.` / `FedProx sanity check passed.`

### Federated training (CARLTON FL)

```python
from main_v3 import run_federated_training

history, weights = run_federated_training(
    communication_rounds=1000,   # paper: B
    local_train_steps=10,        # paper: E
    fedprox_mu=0.01,             # 0.0 → FedAvg
    rho=1.0,                     # federated runs use a local reward
    min_nets=2,
    max_nets=7,                  # training support
    batch_size=32,
    run_name="fedprox",
    save_dir="Train_weights_frl/fedprox",
    seed=0,
)
```

Or:

```bash
python main_v3.py
```

### CTDE baseline (CARLTON)

```bash
python main_centralized.py --help
```

### Fixed evaluation map

```python
from Utils.SetSpecificEnv import set_specific_env

env = set_specific_env("Grid_5_4_150", number_of_channels=10, training=False)
obs, info = env.reset()
```

---

## How one federated round works

```mermaid
sequenceDiagram
  participant Server
  participant NM as Network managers
  participant Env as Simulator

  Server->>NM: broadcast global weights
  loop until episode done
    NM->>Env: channel action
    Env->>NM: QV from SINR
    NM->>NM: store transition in private replay
  end
  NM->>NM: E local DeepMellow steps
  NM->>Server: upload weights
  Server->>Server: FedAvg (FedProx is applied locally)
```

1. Sample a random geometry (`N ∈ {2,…,7}` during training).
2. Broadcast the current global model.
3. Each manager picks channels; the environment returns SINR-based **QV**.
4. Transitions stay in that client’s **private** buffer.
5. Each client takes **E** gradient steps (FedProx adds a proximal penalty toward the broadcast weights).
6. The server averages the uploaded `state_dict`s (**FedAvg**).

---

## Paper settings

| Parameter | Value |
|-----------|-------|
| Channels *K* | 10 |
| Training *N* | 2–7 |
| Evaluation *N* | 2–15 |
| Rounds *B* | 1000 |
| Local steps *E* | 10 |
| FedProx μ | 0.01 |
| ρ (federated) | 1.0 |
| ρ (CTDE) | 0.7 |
| Γ | 500 m |
| Batch | 32 |
| γ | 0.9 |
| MellowMax ω | 0.02 |
| Q-network | 3 × 128, LeakyReLU 0.2 |

Full campaigns (`experiments/run_main_comparison_multiseed.py`) are 30 seeds × 1000 rounds and take many hours. The sanity checks above are enough to verify the code path.

---

## Figures in the manuscript

<p align="center">
  <img src="docs/figs/campaign/throughput_vs_round.png" width="90%" alt="Shannon throughput vs training round">
</p>

<p align="center">
  <img src="docs/figs/campaign/fig13_composite_vs_n.png" width="72%" alt="Composite channel quality versus number of networks">
</p>

Rebuild plots from saved results (no retraining):

```bash
python experiments/replot_paper_figs.py
```

Pack a zip of the paper + simulator (for sharing a snapshot):

```bash
python scripts/pack_paper_release.py
```

Output: `dist/CARLTON_FL_code_and_simulation.zip`.

---

## Citation

```bibtex
@article{cohen2024carlton,
  author  = {Y. Cohen and T. Gafni and R. Greenberg and K. Cohen},
  title   = {{SINR}-aware deep reinforcement learning for distributed dynamic
             channel allocation in cognitive interference networks},
  journal = {IEEE Trans. Wireless Commun.},
  volume  = {24},
  number  = {1},
  pages   = {228--243},
  month   = jan,
  year    = {2025}
}
```

Please also cite the CARLTON FL manuscript when using the federated code in this repository.

---

## License

Research code accompanying the CARLTON / CARLTON FL papers. Academic use: please cite the papers above.
