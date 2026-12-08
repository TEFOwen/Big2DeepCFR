import torch
import numpy as np

from deepcfr.encoding import encode_action_inputs, encode_observation
from deepcfr.training.reservoir import ReservoirBuffer, TrainingSample
from deepcfr.training.strategy import get_strategy, regret_matching

def calculate_regrets(strategy: torch.Tensor, action_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calulcate the node value and instantaneous regret targets.
    
    Returns:
        node_value: Scalar expected value of the current strategy
        regrets: Regret target for each legal action
    """
    if strategy.ndim != 1 or action_values.ndim != 1:
        raise ValueError("Expected 1D tensors")
    if strategy.shape != action_values.shape:
        raise ValueError("Expected tensors of the same shape")

    node_value = torch.dot(strategy, action_values)
    regrets = action_values - node_value

    return node_value, regrets

def sample_action(strategy: torch.Tensor) -> int:
    """Sample an action index from a probability distribution"""
    if strategy.ndim != 1 or strategy.numel() == 0:
        raise ValueError("Expected a non-empty 1D tensor")

    probabilities = strategy.detach()

    if not torch.isfinite(probabilities).all().item():
        raise ValueError("Strategy contains non-finite probabilities")
    if (probabilities < 0.0).any().item():
        raise ValueError("Strategy contains negative probabilities")
    if probabilities.sum().item() <= 0.0:
        raise ValueError("Strategy probabilities must sum to a positive value")

    return torch.multinomial(probabilities, num_samples=1).item()

def make_training_sample(snapshot, targets: torch.Tensor, iteration: int) -> TrainingSample:
    actions = snapshot[7]

    if targets.ndim != 1 or targets.numel() != len(actions):
        raise ValueError("There must be one target for each legal action")

    observations = np.asarray(
        encode_observation(snapshot),
        dtype=np.float32
    )

    action_masks = np.asarray(
        [0 if action is None else action for action in actions],
        dtype=np.uint64
    )

    targets_array = targets.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
    
    return TrainingSample(
        observations=observations,
        actions_masks=action_masks,
        targets=targets_array,
        iteration=iteration
    )

def store_strategy_sample(snapshot, strategy: torch.Tensor, iteration: int, strategy_memory) -> None:
    sample = make_training_sample(snapshot, strategy, iteration)
    strategy_memory.add(sample)

def traverse(
    game, 
    traverser: int, 
    iteration: int, 
    advantage_networks, 
    advantage_memory: ReservoirBuffer[TrainingSample], 
    strategy_memory: ReservoirBuffer[TrainingSample]
) -> float:
    """
    Peform one external-sampling Deep CFR traversal
    
    Return the expected utility from the traverser's perspective.
    """
    snapshot = game.snapshot()

    current_player = snapshot[0]
    winner = snapshot[1]
    actions = snapshot[7]

    if winner is not None:
        return 1.0 if winner == traverser else -1.0

    if not actions:
        raise RuntimeError("Non-terminal state has no legal actions")

    device = next(
        advantage_networks[current_player].parameters()
    ).device

    with torch.no_grad():
        strategy = get_strategy(snapshot, advantage_networks[current_player], device)

        if current_player == traverser:
            action_values = []

            for action_index in range(len(actions)):
                child = game.clone()
                child.step(action_index)

                value = traverse(
                    child,
                    traverser,
                    iteration,
                    advantage_networks,
                    advantage_memory,
                    strategy_memory,
                )

                action_values.append(value)

            action_values = torch.tensor(
                action_values,
                dtype=torch.float32,
                device=device,
            )

            node_value, regrets = calculate_regrets(strategy, action_values)
            sample = make_training_sample(snapshot, regrets, iteration)
            advantage_memory.add(sample)

            return node_value.item()
        else:
            store_strategy_sample(snapshot, strategy, iteration, strategy_memory)

            action_index = sample_action(strategy)

            child = game.clone()
            child.step(action_index)

            return traverse(
                child,
                traverser,
                iteration,
                advantage_networks,
                advantage_memory,
                strategy_memory,
            )
