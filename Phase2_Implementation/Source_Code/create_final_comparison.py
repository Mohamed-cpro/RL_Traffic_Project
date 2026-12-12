from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parent

RESULTS = BASE / "results"

OUTPUT = RESULTS / "final_comparison"

OUTPUT.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD EXPERIMENTAL RESULTS
# ==========================================

files = {
    "DQN": RESULTS / "dqn_evaluation"
           / "medium_cooperative_seed789"
           / "dqn_evaluation.csv",

    "PPO": RESULTS / "ppo_evaluation"
           / "final_medium_seed789"
           / "ppo_evaluation.csv",

    "Baselines": RESULTS / "baselines"
                 / "medium_seed789.csv"
}


for name, path in files.items():

    if not path.exists():

        raise FileNotFoundError(
            f"Missing {name} results: {path}"
        )


dqn = pd.read_csv(files["DQN"])
ppo = pd.read_csv(files["PPO"])
baselines = pd.read_csv(files["Baselines"])


# ==========================================
# PREPARE COMPARISON TABLE
# ==========================================

dqn["controller"] = "DQN"

ppo["controller"] = "PPO"

baselines["controller"] = (
    baselines["controller"]
    .map({
        "fixed_time": "Fixed-Time",
        "actuated": "Actuated"
    })
)

columns = [
    "controller",
    "average_queue",
    "total_waiting",
    "throughput",
    "cumulative_reward",
    "execution_time_seconds"
]


comparison = pd.concat(
    [
        baselines[columns],
        dqn[columns],
        ppo[columns]
    ],
    ignore_index=True
)


order = [
    "Fixed-Time",
    "Actuated",
    "DQN",
    "PPO"
]

comparison["controller"] = pd.Categorical(
    comparison["controller"],
    categories=order,
    ordered=True
)

comparison = comparison.sort_values(
    "controller"
)


# ==========================================
# SAVE RESULTS TABLE
# ==========================================

comparison.to_csv(
    OUTPUT / "final_comparison.csv",
    index=False
)

print("\nFINAL EXPERIMENTAL COMPARISON")

print(comparison.to_string(index=False))


# ==========================================
# GENERATE COMPARISON GRAPHS
# ==========================================

metrics = {

    "average_queue": "Average Queue Length",

    "total_waiting": "Total Waiting Vehicles",

    "throughput": "Traffic Throughput",

    "cumulative_reward": "Cumulative Reward",

    "execution_time_seconds": "Execution Time (seconds)"

}


for metric, title in metrics.items():

    plt.figure(figsize=(9, 6))

    plt.bar(
        comparison["controller"].astype(str),
        comparison[metric]
    )

    plt.title(
        f"Controller Comparison - {title}"
    )

    plt.xlabel("Traffic Controller")

    plt.ylabel(title)

    plt.tight_layout()

    filename = metric + ".png"

    plt.savefig(
        OUTPUT / filename,
        dpi=300
    )

    plt.close()

    print("Saved:", filename)


print("\n====================================")
print("FINAL COMPARISON COMPLETED")
print("====================================")

print("Results directory:", OUTPUT)