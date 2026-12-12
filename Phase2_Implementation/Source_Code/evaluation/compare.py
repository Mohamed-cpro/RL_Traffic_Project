
"""Compare Fixed-Time, Actuated and PPO on the same demand scenarios."""

from pathlib import Path
import time
import pandas as pd
from stable_baselines3 import PPO

from env.traffic_environment import TrafficNetworkEnv
from baselines.fixed_time import FixedTimeController
from baselines.actuated import ActuatedController
from evaluation.metrics import summarize_episode, mean_metrics


def evaluate_controller(
    name,
    scenario,
    model_path=None,
    episodes=3,
    seed_start=100
):
    rows = []

    # Load PPO model only once, before running episodes
    model = None

    if name == "PPO":
        if not model_path:
            raise FileNotFoundError(
                "PPO model path was not provided."
            )

        model_file = Path(model_path)

        # Stable-Baselines3 automatically adds .zip when saving
        if not model_file.exists():
            zip_file = Path(str(model_file) + ".zip")

            if zip_file.exists():
                model_file = zip_file
            else:
                raise FileNotFoundError(
                    f"PPO model not found. Checked: "
                    f"{model_file} and {zip_file}"
                )

        print(f"Loading trained PPO model: {model_file}")
        model = PPO.load(str(model_file))

    elif name not in ["Fixed-Time", "Actuated"]:
        raise ValueError(f"Unknown controller: {name}")

    # Run evaluation episodes
    for episode in range(episodes):

        env = TrafficNetworkEnv(scenario=scenario)
        observation, _ = env.reset(seed=seed_start + episode)

        # Initialize controller
        if name == "Fixed-Time":
            controller = FixedTimeController()
            controller.reset()

        elif name == "Actuated":
            controller = ActuatedController()
            controller.reset()
        start_time = time.perf_counter()
        total_switches = 0
        total_reward = 0.0
        steps = 0
        done = False

        while not done:

            # Select action
            if name == "Fixed-Time":
                action = controller.get_action(
                    observation,
                    step=steps
                )

            elif name == "Actuated":
                action = controller.get_action(observation)

            elif name == "PPO":
                action, _ = model.predict(
                    observation,
                    deterministic=True
                )

            # Execute action
            observation, reward, terminated, truncated, info = env.step(action)

            total_switches += info.get("switches", 0)

            total_reward += reward
            steps += 1

            done = terminated or truncated

        # Collect episode metrics
        execution_time = time.perf_counter() - start_time
        rows.append(
            summarize_episode(
                env,
                total_reward,
                steps,
                total_switches=total_switches,
                execution_time=execution_time,
            )
        )

        env.close()

    # Calculate average metrics
    result = mean_metrics(rows)

    result["controller"] = name
    result["scenario"] = scenario

    return result


def run_comparison(model_path, output_dir, episodes=3):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    scenarios = ["low", "medium", "high", "unbalanced"]
    controllers = ["Fixed-Time", "Actuated", "PPO"]

    for scenario in scenarios:

        for controller in controllers:

            print(
                f"Evaluating {controller} "
                f"in {scenario} traffic..."
            )

            all_results.append(
                evaluate_controller(
                    controller,
                    scenario,
                    model_path=model_path,
                    episodes=episodes
                )
            )

    # Convert results into DataFrame
    df = pd.DataFrame(all_results)

    # Save comparison results
    csv_path = output_dir / "controller_comparison.csv"

    df.to_csv(csv_path, index=False)

    print(f"Saved results: {csv_path}")

    return df