import random

import torch
import big2
from time import perf_counter
import numpy as np

from deepcfr.encoding import encode_value_inputs, mask_to_vector
from deepcfr.networks.advantage import AdvantageNetwork
from deepcfr.training.learn import train_advantage_network, train_strategy_network
from deepcfr.training.reservoir import ReservoirBuffer, TrainingSample
from deepcfr.training.strategy import get_strategy
from deepcfr.training.traversal import traverse


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def mib(nbytes: int) -> float:
    return nbytes / (1024 * 1024)

def generate_value_samples(deck_mask: int, n_cards: int, advantage_networks, n_games: int, device, epsilon: float = 0.01) -> list[tuple[np.ndarray, float]]:
    samples = []
    for _ in range(n_games):
        game = big2.Game(deck_mask, n_cards)

        rollin_player = random.choice([0, 1])
        switch = random.randrange(0, 2*n_cards)

        step = 0
        rows = []
        winner = None
        while True:
            snapshot = game.snapshot()
            winner = snapshot[1]
            if winner is not None:
                break

            current_player = snapshot[0]

            if step == switch or (step < switch and current_player == rollin_player):
                action_index = random.randrange(len(snapshot[7]))
            else:
                strategy = get_strategy(snapshot, advantage_networks[current_player], device=device)
                if step >= switch:
                    strategy = (1 - epsilon) * strategy + epsilon * torch.ones_like(strategy) / len(strategy)
                action_index = torch.multinomial(strategy, num_samples=1).item()

            if step >= switch:
                hands = game.hands()
                state = encode_value_inputs(snapshot, hands[1 - current_player])
                action = mask_to_vector(snapshot[7][action_index])
                row = np.asarray(state + action, dtype=np.float32)
                rows.append((row, current_player))

            game.step(action_index)
            step += 1

        for i in range(len(rows)):
            inputs, player = rows[i]
            value = 1.0 if winner == player else -1.0
            samples.append((inputs, value))

    return samples

def train_deep_cfr(
    deck_mask: int,
    n_cards: int,
    num_iterations: int,
    traversals_per_player: int,
    memory_capacity: int = 10_000,
    advantage_batch_size: int = 16,
    advantage_train_steps: int = 5,
    strategy_batch_size: int = 256,
    strategy_train_steps: int = 100,
    advantage_network_size: list[int] = [128],
    strategy_network_size: list[int] = [128],
    device: str | torch.device | None = None,
):
    """
    Trains a Deep CFR agent for the Big 2 game using the specified parameters.

    Returns a tuple containing:
        - The trained strategy network.
        - A list of the trained advantage networks for each player.
        - A list of the advantage memories for each player.
        - The strategy memory.
        - The training metrics for the strategy network.
        - A history of training metrics for each iteration and player.
    """
    if num_iterations <= 0 or traversals_per_player <= 0:
        raise ValueError("num_iterations and traversals_per_player must be positive integers.")

    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    advantage_networks = [
        AdvantageNetwork(network_size=advantage_network_size).to(device),
        AdvantageNetwork(network_size=advantage_network_size).to(device)
    ]

    advantage_memories = [
        ReservoirBuffer[TrainingSample](memory_capacity),
        ReservoirBuffer[TrainingSample](memory_capacity)
    ]

    strategy_memory = ReservoirBuffer[TrainingSample](memory_capacity)

    history = []
    total_start = perf_counter()

    for iteration in range(1, num_iterations + 1):
        iteration_start = perf_counter()

        print(f"\n{'=' * 60}")
        print(f"Iteration {iteration}/{num_iterations}")
        print(f"{'=' * 60}")

        for player in range(2):
            traversal_values = []

            adv_seen_before = advantage_memories[player].seen
            strategy_seen_before = strategy_memory.seen

            deal_time = 0.0
            traversal_time = 0.0

            for _ in range(traversals_per_player):
                start = perf_counter()
                game = big2.Game(deck_mask, n_cards)
                deal_time += perf_counter() - start

                start = perf_counter()

                value = traverse(
                    game,
                    traverser=player,
                    iteration=iteration,
                    advantage_networks=advantage_networks,
                    advantage_memory=advantage_memories[player],
                    strategy_memory=strategy_memory,
                )

                traversal_values.append(value)
                traversal_time += perf_counter() - start

            sync_device(device)

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            start = perf_counter()

            advantage_networks[player], advantage_metrics = train_advantage_network(
                memory=advantage_memories[player],
                current_iteration=iteration,
                batch_size=advantage_batch_size,
                train_steps=advantage_train_steps,
                network_size=advantage_network_size,
                device=device,
            )

            print_loss_summary("Advantage training loss", advantage_metrics)

            sync_device(device)
            training_time = perf_counter() - start

            if device.type == "cuda":
                peak_allocated = mib(torch.cuda.max_memory_allocated(device))
                peak_reserved = mib(torch.cuda.max_memory_reserved(device))
            else:
                peak_allocated = None
                peak_reserved = None

            mean_value = sum(traversal_values) / len(traversal_values)

            adv_samples_added = advantage_memories[player].seen - adv_seen_before
            strategy_samples_added = strategy_memory.seen - strategy_seen_before

            adv_memory_mib = mib(advantage_memories[player].payload_bytes)
            strategy_memory_mib = mib(strategy_memory.payload_bytes)

            print(f"\nPlayer {player}")
            print(
                f"  Deal generation:     {deal_time:.3f}s"
            )
            print(
                f"  Traversal:            {traversal_time:.3f}s "
                f"({traversal_time / traversals_per_player:.3f}s/game)"
            )
            print(
                f"  Advantage training:  {training_time:.3f}s"
            )
            print(
                f"  Mean traversal value: {mean_value:+.4f}"
            )
            print(
                f"  Advantage samples:   +{adv_samples_added:,} "
                f"(total {len(advantage_memories[player]):,})"
            )
            print(
                f"  Strategy samples:    +{strategy_samples_added:,} "
                f"(total {len(strategy_memory):,})"
            )
            print(
                f"  Advantage memory:    {adv_memory_mib:.2f} MiB"
            )
            print(
                f"  Strategy memory:     {strategy_memory_mib:.2f} MiB"
            )

            if device.type == "cuda":
                print(
                    f"  GPU peak allocated:  {peak_allocated:.2f} MiB"
                )
                print(
                    f"  GPU peak reserved:   {peak_reserved:.2f} MiB"
                )

            val = advantage_metrics["validation"]
            history.append({
                "iteration": iteration,
                "player": player,
                "mean_traversal_value": mean_value,
                "deal_time": deal_time,
                "traversal_time": traversal_time,
                "training_time": training_time,
                "advantage_samples": len(advantage_memories[player]),
                "strategy_samples": len(strategy_memory),
                "advantage_memory_mib": adv_memory_mib,
                "strategy_memory_mib": strategy_memory_mib,
                "gpu_peak_allocated_mib": peak_allocated,
                "gpu_peak_reserved_mib": peak_reserved,
                "adv_train_loss_tail": float(np.mean(advantage_metrics["per_action_mse"][-50:])),
                "adv_val_mse": val["mse"] if val else None,
                "adv_zero_mse": val["zero_baseline_mse"] if val else None,
                "adv_skill": val["skill_vs_zero"] if val else None,
            })

        sync_device(device)
        iteration_time = perf_counter() - iteration_start

        print(f"\nIteration completed in {iteration_time:.3f}s")
        print(
            f"Total reservoir payload: "
            f"{mib(sum(m.payload_bytes for m in advantage_memories) + strategy_memory.payload_bytes):.2f} MiB"
        )

    print("\n" + "=" * 60)
    print("Training average-strategy network")
    print("=" * 60)

    if len(strategy_memory) == 0:
        raise RuntimeError("No strategy samples were collected")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    sync_device(device)
    start = perf_counter()

    strategy_network, strategy_metrics = train_strategy_network(
        memory=strategy_memory,
        final_iteration=num_iterations,
        batch_size=strategy_batch_size,
        train_steps=strategy_train_steps,
        network_size=strategy_network_size,
        device=device,
    )

    print_loss_summary("Strategy training loss", strategy_metrics)

    sync_device(device)
    strategy_training_time = perf_counter() - start

    print(f"Strategy training: {strategy_training_time:.3f}s")

    if device.type == "cuda":
        print(
            f"GPU peak allocated: "
            f"{mib(torch.cuda.max_memory_allocated(device)):.2f} MiB"
        )
        print(
            f"GPU peak reserved: "
            f"{mib(torch.cuda.max_memory_reserved(device)):.2f} MiB"
        )

    total_time = perf_counter() - total_start
    print(f"\nTraining completed in {total_time:.2f}s")

    return (
        strategy_network,
        advantage_networks,
        advantage_memories,
        strategy_memory,
        strategy_metrics,
        history,
    )

def print_loss_summary(name, metrics, window=10):
    print(f"  {name}:")

    for metric_name, values in metrics.items():
        if metric_name.startswith("validation") or values is None:
            continue
        values = np.asarray(values)

        n = min(window, len(values))

        first = values[:n].mean()
        last = values[-n:].mean()

        print(
            f"    {metric_name}: "
            f"{first:.6f} -> {last:.6f} "
            f"(min: {values.min():.6f})"
        )
