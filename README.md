# Multi-Agent Reinforcement Learning for Traffic Signal Control

A four-intersection traffic simulation project comparing Deep Q-Network
(DQN) and Proximal Policy Optimization (PPO) controllers with fixed-time
and actuated baselines. The project also includes explainable-AI
analyses using SHAP and a decision-tree surrogate.

> **Current result:** In the recorded medium-scenario evaluation, the
> actuated baseline performed best. DQN was competitive with fixed-time,
> while PPO performed substantially worse and requires further
> improvement. This README reports the results honestly.

## 1. Project objectives

The project investigates whether reinforcement-learning agents can
reduce congestion in a network of four connected traffic intersections.

The main evaluation metrics are:

-   **Average queue:** average queued vehicles during the episode (lower
    is better).
-   **Total waiting:** accumulated waiting vehicles (lower is better).
-   **Throughput:** vehicles that exit the network (higher is better).
-   **Cumulative reward:** sum of agent rewards; under the current
    negative congestion-based reward, closer to zero is better.
-   **Execution time:** time required for the evaluation run (lower is
    better).

Traffic scenarios, defined in `env/scenarios.py`:

  Scenario       Arrival probability per lane
  ------------ ------------------------------
  Low                                    0.10
  Medium                                 0.30
  High                                   0.60
  Unbalanced       `[0.80, 0.15, 0.80, 0.15]`

## 2. System architecture

The system has five layers:

1.  **Experiment interface:** command-line scripts configure the
    algorithm, scenario, episode/step count, seed, and model directory.
2.  **Learning controllers:** four DQN agents or four PPO agents control
    the four intersections. In cooperative mode, each agent observes
    queue information from two neighboring intersections.
3.  **Traffic environment:** generates vehicles, updates queues and
    signal phases, routes vehicles, calculates rewards, and ends
    episodes.
4.  **Evaluation and baselines:** evaluates saved policies without
    training updates and compares them with fixed-time and actuated
    controllers.
5.  **Explainability and reporting:** SHAP and a decision-tree surrogate
    inspect learned decisions; scripts export CSV results and comparison
    plots.

### System architecture diagram

``` mermaid
flowchart TB
    U["User / Experiment Configuration<br/>scenario • seed • episodes • steps"]
    T["Training Scripts<br/>train_dqn.py • train_ppo.py"]
    E["Evaluation Scripts<br/>evaluate_dqn_single.py<br/>evaluate_ppo.py"]
    B["Baseline Runner<br/>run_baselines.py"]
    D["Four DQN Agents"]
    P["Four PPO Agents"]
    F["Fixed-Time Controller"]
    A["Actuated Controller"]
    S["Traffic Scenarios<br/>low • medium • high • unbalanced"]
    ENV["TrafficEnvironment<br/>env/traffic_env.py"]
    NET["Four-Intersection Network<br/>queues • phases • vehicle routing"]
    M["Metrics and CSV Results<br/>queue • waiting • throughput • reward"]
    X["Explainability<br/>DQN SHAP • PPO Decision-Tree Surrogate"]
    R["Final Comparison<br/>tables • graphs"]

    U --> T
    U --> E
    U --> B
    T --> D
    T --> P
    E --> D
    E --> P
    B --> F
    B --> A
    D --> ENV
    P --> ENV
    F --> ENV
    A --> ENV
    S --> ENV
    ENV --> NET
    NET --> ENV
    ENV --> M
    M --> X
    M --> R
    X --> R
```

### Per-intersection agent loop

``` mermaid
flowchart LR
    Q["4 local lane queues"]
    P["Current phase"]
    G["Elapsed phase time"]
    N["2 neighbor queue values"]
    S["8-value observation"]
    AG["DQN or PPO agent"]
    AC["Action 0 or 1"]
    EN["Traffic environment"]
    OUT["Reward + next observation"]

    Q --> S
    P --> S
    G --> S
    N --> S
    S --> AG
    AG --> AC
    AC --> EN
    EN --> OUT
    OUT --> AG
```

### Environment specification

  -----------------------------------------------------------------------
  Item                                Implementation
  ----------------------------------- -----------------------------------
  Intersections                       4, arranged as a 2 × 2 network

  Agents                              4; one agent per intersection

  Observation size                    8 values per agent

  Observation contents                Four local lane queues, current
                                      phase, phase duration, and two
                                      neighbor queue values

  Actions                             `0` = North-South green; `1` =
                                      East-West green

  Minimum green time                  5 simulation steps before a phase
                                      switch can be applied

  Cooperative mode                    Includes neighboring queue
                                      information

  Steps in the reported comparison    200
  -----------------------------------------------------------------------

The current reward for each intersection is:

`reward = -0.5 × waiting - 0.5 × remaining_queue - 0.2 × switched`

The environment may delay a requested phase change until the
minimum-green constraint is satisfied. Therefore, the requested action
and the phase actually applied may differ on a given step.

## 3. Algorithms and controllers

### DQN

Implemented in `agents/dqn_agent.py`.

-   Four agents, one per intersection.
-   Each agent maps its 8-value observation to Q-values for two actions.
-   Uses experience replay, a target network, and epsilon-greedy
    exploration.
-   During evaluation, exploration is disabled.

### PPO

Implemented in `agents/ppo_agent.py`.

-   Four PPO agents control the four intersections.
-   Each agent receives its local 8-value observation.
-   Training collects action, log-probability, value, and reward
    information before updating the policy.
-   Evaluation loads saved checkpoints and does not perform training or
    policy updates.

The final normalized PPO checkpoint directory used in the reported
evaluation is:

`models/ppo_medium_cooperative_seed123_normalized_v1`

### Baseline controllers

-   **Fixed-time:** alternates the two signal phases after a fixed
    duration.
-   **Actuated:** prefers the direction with the longer observed queue,
    subject to its minimum-green rule.

Implementations: `baselines/fixed_time.py`, `baselines/actuated.py`.

## 4. Repository structure

``` text
Source_Code/
├── agents/
│   ├── dqn_agent.py
│   └── ppo_agent.py
├── baselines/
│   ├── fixed_time.py
│   ├── actuated.py
│   └── run_baselines.py
├── env/
│   ├── traffic_env.py
│   └── scenarios.py
├── evaluation/
│   └── metrics.py
├── xai/
│   ├── shap_analysis.py
│   └── rule_extraction.py
├── models/
│   ├── medium_cooperative_seed123/
│   └── ppo_medium_cooperative_seed123_normalized_v1/
├── results/
│   ├── baselines/
│   ├── dqn_evaluation/
│   ├── ppo_evaluation/
│   ├── final_comparison/
│   └── xai/
├── train_dqn.py
├── train_ppo.py
├── evaluate_dqn_single.py
├── evaluate_ppo.py
├── create_final_comparison.py
└── .gitignore
```

Generated folders can vary depending on the experiments that have been
run.

## 5. Setup

Run commands from the `Source_Code` directory.

Main Python dependencies:

-   NumPy
-   pandas
-   Matplotlib
-   PyTorch
-   scikit-learn
-   SHAP

Install them in the Python environment used for the project:

``` powershell
python -m pip install numpy pandas matplotlib torch scikit-learn shap
```

Check the imports:

``` powershell
python -c "import numpy, pandas, matplotlib, torch, sklearn, shap; print('Dependencies OK')"
```

If the repository contains a `requirements.txt`, use it as the
authoritative dependency list. PyTorch installation can vary by
operating system and CPU/CUDA setup.

## 6. Running the project

### Train DQN

``` powershell
python train_dqn.py --episodes 100 --scenario medium --steps 200 --seed 123
```

Check the script output for the exact model and result directories
created for the selected configuration.

### Train PPO

The normalized PPO experiment used 100 episodes, medium traffic, 200
steps, seed 123, and the `normalized_v1` tag:

``` powershell
python train_ppo.py --episodes 100 --scenario medium --steps 200 --seed 123 --experiment-tag normalized_v1
```

Expected model directory:

``` text
models/ppo_medium_cooperative_seed123_normalized_v1/
```

### Evaluate DQN

``` powershell
python evaluate_dqn_single.py --scenario medium --steps 200 --seed 789 --mode cooperative --model-dir models/medium_cooperative_seed123
```

### Evaluate PPO

``` powershell
python evaluate_ppo.py --scenario medium --steps 200 --seed 789 --model-seed 123 --mode cooperative --model-dir models/ppo_medium_cooperative_seed123_normalized_v1 --output-dir results/ppo_evaluation/final_medium_seed789
```

The PPO evaluation script loads checkpoints and runs the policy without
training or policy updates.

### Evaluate baselines

``` powershell
python -m baselines.run_baselines --scenario medium --steps 200 --seed 789
```

### Run SHAP analysis

``` powershell
python -m xai.shap_analysis
```

### Run PPO decision-tree analysis

``` powershell
python -m xai.rule_extraction --episodes 3 --steps 200 --seed 500
```

### Generate comparison graphs and tables

``` powershell
python create_final_comparison.py
```

Outputs are saved under `results/final_comparison/`.

## 7. Experimental results

### Medium scenario: recorded evaluation

The following results are from the recorded comparison using the medium
scenario, 200 steps, and evaluation seed 789.

  ----------------------------------------------------------------------------------
  Controller   Average queue        Total Throughput ↑       Cumulative    Execution
                           ↓    waiting ↓                      reward ↑   time (s) ↓
  ------------ ------------- ------------ ------------ ---------------- ------------
  Fixed-Time         125.190       25,814          776       -25,194.70       0.0358

  Actuated       **117.545**   **24,293**      **784**   **-23,675.80**   **0.0358**

  DQN                122.385       25,253          776       -24,643.90       0.1301

  PPO                305.570       61,495          381       -61,175.30       0.4381
  ----------------------------------------------------------------------------------

### Interpretation

-   The actuated controller achieved the best average queue, total
    waiting, throughput, and cumulative reward in this recorded run.
-   DQN performed better than fixed-time on average queue, total
    waiting, and cumulative reward, but did not outperform the actuated
    controller.
-   PPO performed substantially worse than the other controllers in this
    evaluation: its queue and waiting were higher and its throughput was
    lower.
-   The learned controllers took longer to evaluate than the simple
    baseline controllers in this run.

**Experimental caution:** this table represents one scenario, one
evaluation seed, and one 200-step run per controller. It does not
establish statistical significance or prove that a controller is
universally better. A stronger evaluation would repeat each controller
over multiple seeds and report mean and standard deviation.

Training reward and evaluation performance are different measurements.
When presenting results, identify the model checkpoint and training seed
used. Do not assume that a training CSV in another experiment folder
describes the exact checkpoint used in evaluation.

## 8. Explainable AI results

### SHAP: DQN Agent 0

The current `xai/shap_analysis.py` script loads the **DQN** checkpoints
and explains the action-value preference of DQN Agent 0. It does not
explain PPO.

Recorded mean absolute SHAP values:

  Feature              Mean absolute SHAP value
  ------------------ --------------------------
  South Queue                           13.1283
  Neighbor 1 Queue                      11.3824
  East Queue                             8.9017
  North Queue                            2.6496
  Current Phase                          2.3939
  Neighbor 2 Queue                       1.3215
  West Queue                             0.8678
  Time in Phase                          0.7106

For the sampled states and the DQN Agent 0 output being explained, South
Queue, Neighbor 1 Queue, and East Queue had the largest measured
contributions.

SHAP importance describes model output over the selected samples. It is
not proof of causation and does not guarantee the same feature ranking
in every traffic state.

### PPO decision-tree surrogate

The `xai/rule_extraction.py` script collects PPO decisions and trains a
small decision tree to imitate them.

Recorded results:

-   Dataset size: **9,600 agent-state decisions**.
-   Action 1: **67.25%**.
-   Action 0: **32.75%**.
-   Training fidelity: **0.9888**.
-   Testing fidelity: **0.9842**.

Recorded feature importance:

  Feature               Importance
  ------------------- ------------
  Lane 0 Queue (NS)       0.870613
  Green Elapsed           0.056266
  Neighbor 1 Queue        0.029975
  Current Phase           0.020582
  Neighbor 2 Queue        0.017367
  Lane 3 Queue (EW)       0.003612
  Agent ID                0.001584
  Lane 1 Queue (EW)       0.000000
  Lane 2 Queue (NS)       0.000000

Testing fidelity of 0.9842 means that the tree reproduced PPO actions
with about 98.42% accuracy on the held-out sample set. This is a
**surrogate explanation**: it approximates the PPO policy and does not
reveal the neural network's exact internal reasoning.

**Keep the analyses distinct:** SHAP currently explains DQN Agent 0; the
decision tree imitates PPO.

## 9. Limitations

1.  The simulated road network contains only four intersections in a 2 ×
    2 layout.
2.  Vehicle arrivals, lane movement, and routing are simplified compared
    with a detailed real-world traffic simulator.
3.  The reported final comparison covers one scenario, one evaluation
    seed, and 200 steps.
4.  The recorded PPO evaluation is worse than the fixed-time, actuated,
    and DQN controllers.
5.  Reward weights influence what the agents learn and may need further
    tuning.
6.  Minimum-green constraints can delay a requested phase change.
7.  SHAP explains DQN output in the current script; the decision tree
    approximates PPO. Neither is a causal explanation.
8.  Decision-tree fidelity is measured on sampled data and may differ on
    unseen traffic conditions.

## 10. Future improvements

-   Evaluate each controller over multiple random seeds and report mean
    ± standard deviation.
-   Repeat comparisons under low, medium, high, and unbalanced traffic.
-   Improve PPO training and reward design, then compare the new
    checkpoint against the same baselines.
-   Test larger networks and more realistic traffic generation and
    routing.
-   Add confidence intervals or statistical tests.
-   Extend explainability analysis to all agents and traffic scenarios.
-   Compare requested actions with the phases actually applied after
    minimum-green constraints.

These are recommendations for future work, not claims that the
improvements have already been implemented.

## 11. Suggested TA demonstration

1.  Show the four-intersection environment and explain the two signal
    actions.
2.  Explain each agent's 8-value observation and cooperative
    neighbor-queue information.
3.  Introduce the fixed-time and actuated baseline controllers.
4.  Explain DQN and PPO training and how saved checkpoints are loaded
    for evaluation.
5.  Show the recorded medium-scenario comparison table and graphs.
6.  Explain why the actuated baseline performed best in the recorded
    run.
7.  Show SHAP feature importance and clarify that it explains DQN Agent
    0.
8.  Show the PPO decision tree and its testing fidelity, clarifying that
    it is a surrogate.
9.  Finish with the limitations and future improvements.

### Key presentation message

This project implements and evaluates a multi-agent
reinforcement-learning traffic-signal-control system. It compares DQN
and PPO with fixed-time and actuated controllers and applies
explainability methods to inspect learned decisions. In the current
recorded medium-scenario experiment, the actuated baseline performs
best, DQN is competitive with fixed-time, and PPO requires further
improvement. The project demonstrates the full experimental workflow and
the importance of comparing learning-based controllers against strong
baselines.

## 12. Submission checklist

-   [ ] Source code and `.gitignore` are committed.
-   [ ] DQN and PPO checkpoint folders used by the evaluation commands
    exist.
-   [ ] Baseline, DQN, and PPO evaluation CSV files are present.
-   [ ] Final comparison graphs and tables are present.
-   [ ] SHAP plots and feature-importance CSV are present.
-   [ ] Decision-tree plot, rules, and fidelity output are present.
-   [ ] Report and presentation use the same metrics as the saved CSV
    files.
-   [ ] The report distinguishes DQN SHAP from the PPO decision-tree
    surrogate.
-   [ ] PPO's recorded performance is described honestly.
