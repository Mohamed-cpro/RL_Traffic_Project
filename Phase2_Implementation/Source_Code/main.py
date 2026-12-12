import argparse
import time
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle, Circle

from env.traffic_env import TrafficEnvironment
from agents.dqn_agent import DQNAgent
from evaluation.metrics import Metrics


# ==========================
# Project paths
# ==========================

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


# ==========================
# Graphical traffic display
# ==========================

def draw_traffic(ax, env, info, scenario):

    ax.clear()

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    ax.set_aspect("equal")
    ax.set_facecolor("#e8f0e8")

    positions = [
        (2.5, 7.5),
        (7.5, 7.5),
        (2.5, 2.5),
        (7.5, 2.5)
    ]

    road_width = 0.9

    # Draw horizontal roads

    for y in [2.5, 7.5]:

        ax.add_patch(
            Rectangle(
                (0, y - road_width / 2),
                10,
                road_width,
                color="#555555"
            )
        )

        ax.plot(
            [0, 10],
            [y, y],
            color="white",
            linestyle="--",
            alpha=0.6
        )

    # Draw vertical roads

    for x in [2.5, 7.5]:

        ax.add_patch(
            Rectangle(
                (x - road_width / 2, 0),
                road_width,
                10,
                color="#555555"
            )
        )

        ax.plot(
            [x, x],
            [0, 10],
            color="white",
            linestyle="--",
            alpha=0.6
        )

    # Draw intersections and signals

    for i, (x, y) in enumerate(positions):

        phase = env.phases[i]

        ns_color = "limegreen" if phase == 0 else "red"
        ew_color = "limegreen" if phase == 1 else "red"

        ax.add_patch(
            Rectangle(
                (x - 0.45, y - 0.45),
                0.9,
                0.9,
                color="#333333"
            )
        )

        # North and South signals

        ax.add_patch(
            Circle(
                (x - 0.65, y + 0.65),
                0.13,
                color=ns_color
            )
        )

        ax.add_patch(
            Circle(
                (x + 0.65, y - 0.65),
                0.13,
                color=ns_color
            )
        )

        # East and West signals

        ax.add_patch(
            Circle(
                (x + 0.65, y + 0.65),
                0.13,
                color=ew_color
            )
        )

        ax.add_patch(
            Circle(
                (x - 0.65, y - 0.65),
                0.13,
                color=ew_color
            )
        )

        # Display queue lengths

        north, east, south, west = env.queues[i]

        ax.text(
            x, y + 1.1,
            f"N: {north}",
            ha="center",
            color="black",
            fontweight="bold",
            bbox=dict(
                facecolor="white",
                alpha=0.8,
                edgecolor="none"
            )
        )

        ax.text(
            x + 1.2, y,
            f"E: {east}",
            ha="center",
            fontweight="bold",
            bbox=dict(
                facecolor="white",
                alpha=0.8,
                edgecolor="none"
            )
        )

        ax.text(
            x, y - 1.1,
            f"S: {south}",
            ha="center",
            fontweight="bold",
            bbox=dict(
                facecolor="white",
                alpha=0.8,
                edgecolor="none"
            )
        )

        ax.text(
            x - 1.2, y,
            f"W: {west}",
            ha="center",
            fontweight="bold",
            bbox=dict(
                facecolor="white",
                alpha=0.8,
                edgecolor="none"
            )
        )

        # Agent name

        ax.text(
            x, y,
            f"A{i}",
            color="white",
            ha="center",
            va="center",
            fontweight="bold"
        )

        phase_name = (
            "NS GREEN"
            if phase == 0
            else "EW GREEN"
        )

        ax.text(
            x, y + 1.65,
            f"Agent {i} | {phase_name}",
            ha="center",
            fontsize=9,
            fontweight="bold"
        )

    ax.set_title(
        "Multi-Agent DQN Traffic Control\n"
        f"Scenario: {scenario.capitalize()} | "
        f"Step: {env.current_step}\n"
        f"Queue: {info['queue_length']} | "
        f"Throughput: {info['throughput']}",
        fontsize=12,
        fontweight="bold"
    )

    ax.set_xticks([])
    ax.set_yticks([])


def main():

    # ==========================
    # Command-line arguments
    # ==========================

    parser = argparse.ArgumentParser(
        description="DQN Traffic Signal Demonstration"
    )

    parser.add_argument(
        "--scenario",
        choices=["low", "medium", "high", "unbalanced"],
        default="medium"
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=100
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=456
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0.1
    )

    parser.add_argument(
        "--no-gui",
        action="store_true"
    )

    parser.add_argument(
        "--independent",
        action="store_true"
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MODELS_DIR
    )
    parser.add_argument(
    "--experiment-tag",
    type=str,
    default="",
    help="Optional tag to preserve separate experiments."
)

    args = parser.parse_args()

    if args.steps < 1 or args.delay < 0:
        parser.error(
            "Steps must be positive and delay cannot be negative."
        )

    torch.set_num_threads(1)

    cooperative = not args.independent

    model_dir = args.model_dir

    if not model_dir.is_absolute():
        model_dir = BASE_DIR / model_dir

    mode = (
        "cooperative"
        if cooperative
        else "independent"
    )

    DEMO_DIR = (
        RESULTS_DIR
        / "demo"
        / f"{args.scenario}_{mode}_seed{args.seed}"
    )

    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    # ==========================
    # Create environment
    # ==========================

    env = TrafficEnvironment(
        scenario=args.scenario,
        cooperative=cooperative,
        max_steps=args.steps,
        seed=args.seed
    )

    agents = [
        DQNAgent(
            state_size=env.state_size,
            action_size=env.action_size
        )
        for _ in range(env.num_agents)
    ]

    print("=" * 65)
    print("MULTI-AGENT DQN TRAFFIC CONTROL DEMO")
    print("=" * 65)

    # ==========================
    # Load trained agents
    # ==========================

    for i, agent in enumerate(agents):

        model_path = model_dir / f"dqn_agent_{i}.pth"

        if not model_path.exists():

            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                "Move your trained models into Source_Code/models "
                "or specify the correct --model-dir."
            )

        agent.load(model_path)
        agent.model.eval()

        print(f"Agent {i} loaded successfully.")

    print(f"\nScenario: {args.scenario}")
    print(f"Mode: {mode}")
    print(f"Simulation steps: {args.steps}")

    # ==========================
    # Initialize simulation
    # ==========================

    states = env.reset()

    metrics = Metrics()

    done = False

    history = []
    decisions = []

    start_time = time.perf_counter()

    if not args.no_gui:

        plt.ion()

        fig, ax = plt.subplots(
            figsize=(9, 9)
        )

        fig.tight_layout()

    # ==========================
    # Simulation loop
    # ==========================

    while not done:

        actions = [
            agents[i].act(
                states[i],
                training=False
            )
            for i in range(env.num_agents)
        ]

        states, rewards, done, info = env.step(
            actions
        )

        metrics.update(rewards, info)

        print(f"\nStep: {env.current_step}")
        print("-" * 65)

        for i in range(env.num_agents):

            phase = (
                "North-South"
                if env.phases[i] == 0
                else "East-West"
            )

            print(
                f"Agent {i} | "
                f"Queues: {env.queues[i]} | "
                f"Green: {phase:<12} | "
                f"Reward: {rewards[i]:.2f}"
            )

            decisions.append({
                "step": env.current_step,
                "agent": i,
                "requested_action": actions[i],
                "applied_phase": int(env.phases[i]),
                "north_queue": int(env.queues[i, 0]),
                "east_queue": int(env.queues[i, 1]),
                "south_queue": int(env.queues[i, 2]),
                "west_queue": int(env.queues[i, 3]),
                "reward": float(rewards[i])
            })

        print(f"Total Queue: {info['queue_length']}")
        print(f"Total Waiting: {info['total_waiting']}")
        print(f"Throughput: {info['throughput']}")

        history.append({
            "step": env.current_step,
            "queue_length": info["queue_length"],
            "total_waiting": info["total_waiting"],
            "throughput": info["throughput"],
            "reward": float(np.sum(rewards))
        })

        # Update graphical display

        if not args.no_gui:

            if plt.fignum_exists(fig.number):

                draw_traffic(
                    ax,
                    env,
                    info,
                    args.scenario
                )

                fig.canvas.draw_idle()

                plt.pause(max(args.delay, 0.001))

            else:

                args.no_gui = True

        else:

            if args.delay > 0:

                time.sleep(args.delay)

    elapsed_time = time.perf_counter() - start_time

    # ==========================
    # Final evaluation
    # ==========================

    final_results = metrics.calculate(info)

    final_results["execution_time_seconds"] = elapsed_time
    final_results["scenario"] = args.scenario
    final_results["mode"] = mode
    final_results["seed"] = args.seed

    print("\n" + "=" * 65)
    print("FINAL EVALUATION RESULTS")
    print("=" * 65)

    for key, value in final_results.items():

        if isinstance(value, (int, float)):

            print(f"{key:<30}: {value:.2f}")

        else:

            print(f"{key:<30}: {value}")

    # ==========================
    # Save demonstration results
    # ==========================

    df = pd.DataFrame(history)

    df.to_csv(
        DEMO_DIR / "simulation_history.csv",
        index=False
    )

    pd.DataFrame([final_results]).to_csv(
        DEMO_DIR / "final_evaluation.csv",
        index=False
    )

    pd.DataFrame(decisions).to_csv(
        DEMO_DIR / "agent_decisions.csv",
        index=False
    )

    # Save final traffic visualization

    if not args.no_gui:

        fig.savefig(
            DEMO_DIR / "traffic_simulation.png",
            dpi=200,
            bbox_inches="tight"
        )

    # ==========================
    # Generate evaluation graphs
    # ==========================

    graph_metrics = {
        "queue_length": "Network Queue Length",
        "total_waiting": "Cumulative Waiting",
        "throughput": "Cumulative Throughput",
        "reward": "Network Reward"
    }

    for metric, label in graph_metrics.items():

        graph, graph_ax = plt.subplots(
            figsize=(10, 5)
        )

        graph_ax.plot(
            df["step"],
            df[metric],
            color="steelblue",
            linewidth=2
        )

        graph_ax.set_xlabel("Simulation Step")
        graph_ax.set_ylabel(label)

        graph_ax.set_title(
            f"DQN Evaluation - {label}"
        )

        graph_ax.grid(alpha=0.3)

        graph.tight_layout()

        graph.savefig(
            DEMO_DIR / f"{metric}.png",
            dpi=200
        )

        plt.close(graph)

    print("\n" + "=" * 65)
    print("DEMONSTRATION COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"Results saved in:\n{DEMO_DIR}")

    if not args.no_gui:

        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()