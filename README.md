# HyFURE: Hybrid Fuzzy Reinforcement Learning

**Best Paper Award | IEEE IConSCEPT 2025**

Adaptive traffic signal control using a Deep Q-Network (DQN), fuzzy urgency and vehicle-class priorities, evaluated in a four-approach SUMO intersection. This repository is a cleaned, portable extraction of the original 2025 simulation experiments.

## Publication

Subramaniam, S. B., Vijey Arvind, M., HarshivPranav, N., Sushmitha, K., Vignesh, M., and Geetha, A. V. (2025). *HyFURE - Hybrid Fuzzy Reinforcement for Adaptive Class-based Traffic Control*. 2025 International Conference on Signal Processing, Computation, Electronics, Power and Telecommunication (IConSCEPT), IEEE.

[IEEE Xplore paper](https://ieeexplore.ieee.org/document/11436635) · [DOI: 10.1109/IConSCEPT66142.2025.11436635](https://doi.org/10.1109/IConSCEPT66142.2025.11436635)

## Approach

The study compared an existing fixed-time signal programme, a conventional DQN controller and a hybrid fuzzy-DQN controller. The hybrid implementation adds a directional urgency score to the lane-count and lane-wait observations. Vehicle classes are represented by tier weights in the historical reward.

```mermaid
flowchart LR
    A[SUMO intersection] --> B[Lane counts and waiting times]
    B --> C[Fuzzy urgency scores]
    B --> D[DQN state]
    C --> D
    D --> E[DQN signal selection]
    E --> A
    A --> F[Waiting-time change and vehicle tiers]
    C --> F
    F --> G[Reward and replay]
    G --> E
```

The historical DQN uses two 128-unit hidden layers, experience replay, an epsilon-greedy policy and a target network. The fuzzy module uses low, medium and high membership functions for lane count and waiting time.

## Recorded results

The following numbers are saved summaries from the original notebook runs, not a fresh reproduction of the publication.

| Metric (seconds) | Fixed time | DQN | Fuzzy DQN |
| --- | ---: | ---: | ---: |
| Mean lane waiting-time sum | 568.11 | 171.87 | 131.25 |
| Mean ambulance waiting (active vehicles) | 20.49 | See note | 2.47 |
| Mean truck waiting (active vehicles) | 52.14 | See note | 18.44 |
| Mean bus waiting (active vehicles) | 46.95 | See note | 11.90 |

![Historical waiting-time summaries](results/historical_waiting_times.png)

Relative to the fixed-time run, the saved hybrid run recorded a 76.9% lower mean lane waiting-time sum and an 87.9% lower active-ambulance waiting average. The paper abstract separately reports approximate reductions of 70% in overall congestion and 88% in ambulance waiting time. These are not interchangeable claims.

**Metric note:** The baseline and hybrid calculate a per-step mean for each vehicle class (zero when the class is absent), whereas the original plain DQN notebook sums class waiting at each step. Its class results are retained with that label in [historical_summary.csv](results/historical_summary.csv), but are not compared directly in the table or figure. These are snapshot metrics, not completed-trip waiting times.

## Repository contents

| Path | Purpose |
| --- | --- |
| `experiments/fixed_time.py` | Original fixed-time comparison |
| `experiments/dqn.py` | Original DQN without fuzzy urgency |
| `experiments/hybrid_fuzzy_dqn.py` | Original hybrid DQN with fuzzy urgency and tier weights |
| `simulation/` | SUMO intersection network, routes and simulation configuration |
| `results/` | Aggregate notebook summaries and a figure generated from them |

## Running the experiments

Install [SUMO](https://sumo.dlr.de/docs/Downloads.php) and ensure its executable is available on your PATH. Python 3.10 is recommended for this historical TensorFlow implementation.

```bash
python -m pip install -r requirements.txt
python experiments/fixed_time.py
python experiments/dqn.py
python experiments/hybrid_fuzzy_dqn.py
```

By default each script runs 5,000 simulation steps with headless SUMO. Set the environment variable `SUMO_BINARY=sumo-gui` for visual simulation or `HYFURE_STEPS` for a shorter run. On Windows, set these variables using PowerShell's `$env:SUMO_BINARY = "sumo-gui.exe"` and `$env:HYFURE_STEPS = "100"` syntax. A short run is a smoke check, not an evaluation.

Fresh trace CSVs and locally generated checkpoints are saved to the ignored `outputs/` folder. No historical checkpoints or simulation logs are included. The dependencies and SUMO configuration should be verified in a compatible local environment before running the experiments.

## Scope and limitations

This extraction preserves the historical methods and signal settings rather than silently replacing the published experiment. Paths, output handling and the plotting labels were cleaned up after publication; the original checkpoints are not loaded automatically.

The original runs used different vehicle-class arrival distributions and did not use a common seeded demand trace. The DQN transition was recorded at the same simulation step, the urgency index ordering differed from the signal ordering, and the tier reward depended on vehicle presence rather than directly measuring service of the chosen class. The baseline and hybrid class-average metrics also included zero observations when that class was absent. In addition, the original controllers select defined phases without a separate controlled yellow-transition procedure. These issues limit what can be concluded from the recorded results.

A controlled rerun with matched traffic demand, action-aligned transitions, consistent trip-level metrics and explicit clearance intervals is needed before treating the reductions as generalisable. This code is a simulation research artifact, not a deployable traffic control system.

## Attribution

The published research is credited to all six authors listed above. No permissive open-source licence is supplied. Please cite the paper when referring to this work; seek the appropriate rights holders' permission for reuse or redistribution.
