import argparse
import sys
import time
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from env.traffic_env import TrafficEnvironment

from baselines.fixed_time import FixedTimeController
from baselines.actuated import ActuatedController

from evaluation.metrics import Metrics


def run_controller(env, controller, controller_name):

    states = env.reset()

    controller.reset()

    metrics = Metrics()

    start_time = time.perf_counter()

    info = None

    for step in range(env.max_steps):

        # Get actions from the selected controller
        if controller_name == "fixed_time":

            actions = controller.get_action(
                observation=states,
                step=step
            )

        else:

            actions = controller.get_action(states)

        # Apply actions to the traffic environment
        states, rewards, done, info = env.step(actions)

        # Update evaluation metrics
        metrics.update(rewards, info)

        if done:
            break

    execution_time = time.perf_counter() - start_time

    result = metrics.calculate(info)

    result["execution_time_seconds"] = round(
        execution_time, 4
    )

    return result


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate traditional traffic controllers."
    )

    parser.add_argument(
        "--scenario",
        default="medium",
        choices=["low", "medium", "high", "unbalanced"]
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=200
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=456
    )

    parser.add_argument(
        "--green-steps",
        type=int,
        default=10
    )

    parser.add_argument(
        "--min-green",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be positive")

    if args.green_steps < 1:
        parser.error("--green-steps must be positive")

    if args.min_green < 0:
        parser.error("--min-green cannot be negative")

    print("=" * 60)
    print("BASELINE TRAFFIC CONTROLLER EVALUATION")
    print("=" * 60)

    print("Scenario:", args.scenario)
    print("Steps:", args.steps)
    print("Seed:", args.seed)

    results = []

    # ==========================================
    # FIXED-TIME CONTROLLER
    # ==========================================

    env = TrafficEnvironment(
        scenario=args.scenario,
        cooperative=True,
        max_steps=args.steps,
        seed=args.seed
    )

    fixed_controller = FixedTimeController(
        num_intersections=4,
        green_steps=args.green_steps
    )

    fixed_result = run_controller(
        env,
        fixed_controller,
        "fixed_time"
    )

    fixed_result.update({
        "controller": "fixed_time",
        "scenario": args.scenario,
        "steps": args.steps,
        "seed": args.seed
    })

    results.append(fixed_result)

    print("\nFIXED-TIME RESULTS")

    for key, value in fixed_result.items():
        print(f"{key:30}: {value}")

    # ==========================================
    # ACTUATED CONTROLLER
    # ==========================================

    env = TrafficEnvironment(
        scenario=args.scenario,
        cooperative=True,
        max_steps=args.steps,
        seed=args.seed
    )

    actuated_controller = ActuatedController(
        num_intersections=4,
        min_green_steps=args.min_green
    )

    actuated_result = run_controller(
        env,
        actuated_controller,
        "actuated"
    )

    actuated_result.update({
        "controller": "actuated",
        "scenario": args.scenario,
        "steps": args.steps,
        "seed": args.seed
    })

    results.append(actuated_result)

    print("\nACTUATED RESULTS")

    for key, value in actuated_result.items():
        print(f"{key:30}: {value}")

    # ==========================================
    # SAVE RESULTS
    # ==========================================

    output_dir = BASE / "results" / "baselines"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir /
        f"{args.scenario}_seed{args.seed}.csv"
    )

    df = pd.DataFrame(results)

    df.to_csv(
        output_file,
        index=False
    )

    print("\n" + "=" * 60)
    print("BASELINE EVALUATION COMPLETED")
    print("=" * 60)

    print("\nCOMPARISON")

    print(
        df[
            [
                "controller",
                "average_queue",
                "total_waiting",
                "throughput",
                "cumulative_reward"
            ]
        ].to_string(index=False)
    )

    print("\nResults saved:", output_file)


if __name__ == "__main__":
    main()