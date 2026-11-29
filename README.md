<p align="center">
  <img src="figures/logo.png" alt="IMP-act Logo" width="40%">
</p>

<h2 align="center">IMP-act: JAX-Accelerated Multi-Agent Reinforcement Learning Benchmarks for Scaling Infrastructure Management Planning</h2>

![Python version](https://img.shields.io/badge/Python-3.10-blue)
![JAX version](https://img.shields.io/badge/JAX-0.4.30-orange)
[![License](https://img.shields.io/github/license/AI-for-Infrastructure-Management/imp-act)](LICENSE)

This repository is the official implementation of the research and environments described in *IMP-act: JAX-Accelerated Multi-Agent Reinforcement Learning Benchmarks for Scaling Infrastructure Management Planning*.

Please refer to [imp-act-JaxMARL](https://github.com/AI-for-Infrastructure-Management/imp-act-JaxMARL) and its [reproduction guide](https://github.com/AI-for-Infrastructure-Management/imp-act-JaxMARL/blob/main/Reproducing_Results.md) for the reproduction of all results presented in the paper.

## Environment Overview 🌍
The infrastructure management planning (imp-act) environment simulates a real-world road network consisting of multiple road edges, decomposed into distinct road segments, which must be adequately maintained over a planning horizon. The environment involves multiple agents, where each agent is responsible for maintaining a road segment in order to minimize certain shared objectives while meeting specific budget constraints.

<p align="center">
  <img src="figures/Figure_1.svg" alt="IMP-act Environment Overview" width="85%">
 </p>

IMP-act includes 37 environments, ranging from 12 agents to 1,090 agents. Each environment has five variants: four with different budget constraints and one without traffic simulation.

<p align="center">
  <img src="figures/environments_overview.svg" alt="The road networks of the 37 IMP-act environments and their numbers of agents" width="100%">
</p>

Some representative examples of IMP-act's heterogeneous maps are shown below:

<p align="center">
  <img src="figures/environment_cards.svg" alt="Cologne-v1, CologneBonnDusseldorf-v1, France and Spain on a basemap" width="100%">
</p>

## Backends ⚙️

<p align="center">
  <img src="figures/logo+MARL_repos.png" alt="IMP-act and MARL Repositories" width="100%">
</p>

IMP-act provides two environment backends:
- **🧮 NumPy environments**  
  Ideal for prototyping with PyTorch on smaller environments and integration with PyTorch-based MARL frameworks such as [PyMARL](https://github.com/oxwhirl/pymarl) or [EPyMARL](https://github.com/uoe-agents/epymarl). See our [EPyMARL adaptation](https://github.com/AI-for-Infrastructure-Management/imp-act-EPyMARL) for details.

- **⚡ JAX environments**  
  Highly optimized for scalability and parallelization on GPUs/TPUs. Used for large-scale experiments in our paper and for integration with [JaxMARL](https://github.com/FLAIROx/JaxMARL). See our [JaxMARL adaptation](https://github.com/AI-for-Infrastructure-Management/imp-act-JaxMARL) for details.

Both environments have been tested for equivalence via unit tests (see `tests/test_jax_environment.py` directory).

## Installation 🛠️

### 1. Prerequisites 📋
* 🐍 Python: >=3.9, and we recommend Python 3.10, which was used for the experiments in the paper (Note: For using PyMARL or EPyMARL with the NumPy environments, Python < 3.10 is required).
* ⚙️ JAX: the JAX environments use `jax==0.4.30`, which was used for the experiments in the paper. For hardware other than CPUs and NVIDIA GPUs, refer to the [official JAX installation guide](https://github.com/google/jax#installation).

### 2. Install the dependencies 📦
The dependencies are pinned in `uv.lock` for [uv](https://docs.astral.sh/uv/) and in [requirements/](requirements/) for pip. We recommend uv, which also installs Python 3.10 and is considerably faster than pip.

#### Option A: uv (recommended)
<details>
<summary>Installing uv</summary>

If uv is not installed, the easiest ways to install it are listed below, and further options are given in the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/),
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh  # macOS and Linux
brew install uv                                  # macOS with Homebrew
pip install uv                                   # any system with Python and pip
```
On Windows, uv can be installed in PowerShell with `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`.
</details>

After [installing uv](https://docs.astral.sh/uv/getting-started/installation/), the following command creates the virtual environment `.venv` and installs IMP-act with the JAX environments (`jax`), the visualization tools (`vis`) and the development tools,
```bash
uv sync --extra jax --extra vis
source .venv/bin/activate
```

For the GPU version (Linux with an NVIDIA GPU and CUDA 12), the `jax-gpu` extra installs the CUDA build of JAX instead,
```bash
uv sync --extra jax-gpu --extra vis
source .venv/bin/activate
```

Similarly, the `jax-profiling` extra installs the dependencies for profiling the JAX environments (see [profiling/](profiling/README.md)).

#### Option B: pip
If uv is not available, the pinned versions can be installed with pip into a virtual environment created with Python 3.10,
```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements/cpu.txt  # or requirements/gpu.txt for the GPU version
pip install --no-deps -e .
```

### 3. Verify Installation (Optional) ✅
To verify that the installation was successful, you can run the following command:
```bash
# ensure you are in the root directory of the repository, and pytest is installed
pytest -v
```

## Getting Started 🚀

### Example: Using the JAX Environment

```python
import jax
from imp_act import make

key = jax.random.PRNGKey(42)
key, reset_key, act_key, step_key = jax.random.split(key, 4)

# Initialize an IMP-act JAX environment
env = make("ToyExample-v2-jax")

# Reset the environment
obs, state = env.reset(reset_key)

# Samples random actions for all agents
actions = env.action_space().sample(act_key)

# Step the environment
next_obs, next_state, rewards, dones, infos = env.step(step_key, state, actions)
```

### Example: Using the NumPy Environment

```python
import numpy as np
from imp_act import make

# Initialize an IMP-act NumPy environment
env = make("ToyExample-v2")

# Reset the environment
obs = env.reset()

# Samples random actions for all agents
actions = np.random.randint(len(env.action_map), size=env.num_edges)
actions = actions.reshape(-1, 1) # reshape to (num_edges, 1)

# Step the environment
next_obs, reward, done, info = env.step(actions)
```

## Results 📈
![Figure 4](figures/Figure_4.png)
Best expected return of each of the 10 training seeds of every MARL algorithm in the constrained and unconstrained environments, normalized with respect to the prioritized segment-based heuristic policy H<sub>PS</sub>. VDN<sub>BA</sub> denotes the VDN policy with budget-aware action selection (Figure 4 in the paper).

<details>
<summary>Detailed Results</summary>

Best expected return of each algorithm in each environment, i.e. the highest value over all training seeds and evaluation checkpoints, normalized with respect to H<sub>PS</sub>, with its 95% CI (Table 1 in the paper). The best performance per environment, without VDN<sub>BA</sub><sup>\*</sup>, is highlighted in bold, and performances whose 95% CI overlaps with it are marked with \*. VDN<sub>BA</sub><sup>\*</sup> is the VDN policy with post-training budget-aware action selection, which applies only to the constrained environments.

### ToyExample

| Algorithm | Constrained<br>H<sub>PS</sub> = -473.98M | Unconstrained<br>H<sub>PS</sub> = -137.06M |
| :-- | --: | --: |
| H<sub>PS</sub> | 0.00% [-0.60, 0.65] | 0.00% [-0.40, 0.37] |
| VDN<sub>BA</sub><sup>\*</sup> | +16.39% [15.81, 16.89] | -- |
| VDN | *+14.34% [13.75, 14.87] | *+2.45% [2.09, 2.76] |
| QMIX | **+14.68%** [14.06, 15.22] | **+2.90%** [2.56, 3.21] |
| MAPPO | *+14.31% [13.70, 14.83] | *+2.35% [1.92, 2.75] |
| IPPO | +11.91% [11.34, 12.52] | +1.73% [1.33, 2.15] |

### Cologne

| Algorithm | Moderate (300M)<br>H<sub>PS</sub> = -5.78B | Limited (200M)<br>H<sub>PS</sub> = -12.53B | Critical (150M)<br>H<sub>PS</sub> = -17.03B | Unconstrained<br>H<sub>PS</sub> = -3.85B |
| :-- | --: | --: | --: | --: |
| H<sub>PS</sub> | 0.00% [-0.57, 0.61] | 0.00% [-0.34, 0.33] | 0.00% [-0.27, 0.26] | 0.00% [-0.20, 0.21] |
| VDN<sub>BA</sub><sup>\*</sup> | +24.07% [23.75, 24.38] | +18.81% [18.47, 19.18] | +14.31% [14.07, 14.54] | -- |
| VDN | +21.80% [21.46, 22.15] | *+17.10% [16.75, 17.45] | **+13.07%** [12.82, 13.31] | -0.55% [-0.77, -0.36] |
| QMIX | *+22.38% [22.02, 22.71] | **+17.25%** [16.90, 17.58] | +12.40% [12.18, 12.64] | **+0.62%** [0.43, 0.81] |
| MAPPO | **+22.63%** [22.29, 22.97] | +12.29% [11.97, 12.63] | +10.66% [10.43, 10.91] | *+0.53% [0.31, 0.77] |
| IPPO | +21.06% [20.73, 21.41] | +2.84% [2.48, 3.22] | -5.78% [-6.05, -5.54] | *+0.28% [0.03, 0.54] |

### CologneBonnDusseldorf

| Algorithm | Constrained<br>H<sub>PS</sub> = -43.81B | Unconstrained<br>H<sub>PS</sub> = -14.67B |
| :-- | --: | --: |
| H<sub>PS</sub> | 0.00% [-0.26, 0.28] | **0.00%** [-0.15, 0.16] |
| VDN<sub>BA</sub><sup>\*</sup> | +22.64% [22.37, 22.89] | -- |
| VDN | +20.40% [20.10, 20.65] | -5.69% [-5.85, -5.54] |
| QMIX | **+24.11%** [23.83, 24.36] | *-0.07% [-0.21, 0.06] |
| MAPPO | +11.67% [11.30, 11.97] | -1.39% [-1.56, -1.21] |
| IPPO | +5.01% [4.67, 5.35] | -1.38% [-1.56, -1.20] |

</details>

## Extending the Environments 🧩
Researchers can modify simulation parameters through the environment configuration files. Each environment has a YAML configuration files under `imp_act/environments/presets/`, where budgets, traffic assignment parameters, maintenance parameters etc. can be modified. 

In addition to modifying these settings, researchers can also add new maps. We provide a script [`create_large_graph.py`](imp_act/environments/dev/create_large_graph.py), located in `imp_act/environments/dev/`, which can:
- 🗺️ Export subgraphs from the European road network by coordinate range.
- 🌍 Export full country-level graphs (e.g., `-c BE` for Belgium).
- 📊 Optionally attach traffic demand data to the new network.

## Citation 
If you use this code in your research, please cite our paper as soon as it is published. The BibTeX entry will be provided here.
