import numpy as np
import torch
from torch import nn
import random

from deepcfr.encoding import encode_training_sample
from deepcfr.networks.advantage import AdvantageNetwork
from deepcfr.networks.strategy import StrategyNetwork
from deepcfr.networks.value import ValueNetwork
from deepcfr.training.reservoir import ReservoirBuffer, TrainingSample

@torch.no_grad()
def evaluate_advantage(network, samples, device, chunk_size=512):
    was_training = network.training
    network.eval()
    sq_err = sq_tgt = n_actions = 0.0
    w_loss = w_sum = 0.0

    for start in range(0, len(samples), chunk_size):
        batch = samples[start:start + chunk_size]
        x = torch.as_tensor(
            np.concatenate([encode_training_sample(sample) for sample in batch]),
            dtype=torch.float32, device=device,
        )
        y = torch.as_tensor(
            np.concatenate([sample.targets for sample in batch]),
            dtype=torch.float32, device=device,
        )
        pred = network(x)
        counts = [len(sample.actions_masks) for sample in batch]

        per_sample = torch.stack([
            ((p - t) ** 2).sum()
            for p, t in zip(pred.split(counts), y.split(counts))
        ])
        w = torch.tensor([sample.iteration for sample in batch], dtype=torch.float32, device=device)

        w_loss += (w * per_sample).sum().item()
        w_sum += w.sum().item()
        sq_err += ((pred - y) ** 2).sum().item()
        sq_tgt += (y ** 2).sum().item()
        n_actions += len(y)

    network.train(was_training)
    mse = sq_err / n_actions
    zero_mse = sq_tgt / n_actions
    return {
        "weighted_loss": w_loss / w_sum,
        "mse": mse,
        "zero_baseline_mse": zero_mse,
        "skill_vs_zero": 1.0 - mse / zero_mse if zero_mse > 0 else float("nan"),
    }

@torch.no_grad()
def evaluate_strategy(network, samples, device, chunk_size=512):
    was_training = network.training
    network.eval()
    w_loss = w_sum = 0.0
    sq_err = sq_uniform = n_actions = 0.0

    for start in range(0, len(samples), chunk_size):
        batch = samples[start:start + chunk_size]
        x = torch.as_tensor(
            np.concatenate([encode_training_sample(s) for s in batch]),
            dtype=torch.float32, device=device,
        )
        y = torch.as_tensor(
            np.concatenate([s.targets for s in batch]),
            dtype=torch.float32, device=device,
        )
        counts = [len(s.actions_masks) for s in batch]

        logits = network(x)
        policies = [torch.softmax(g, dim=0) for g in logits.split(counts)]
        targets = y.split(counts)

        per_sample = torch.stack([((p - t) ** 2).sum() for p, t in zip(policies, targets)])
        uniform = torch.stack([((1.0 / len(t) - t) ** 2).sum() for t in targets])
        w = torch.tensor([s.iteration for s in batch], dtype=torch.float32, device=device)

        w_loss += (w * per_sample).sum().item()
        w_sum += w.sum().item()
        sq_err += per_sample.sum().item()
        sq_uniform += uniform.sum().item()
        n_actions += len(y)

    network.train(was_training)
    return {
        "weighted_loss": w_loss / w_sum,
        "mse": sq_err / n_actions,
        "uniform_baseline_mse": sq_uniform / n_actions,
        "skill_vs_uniform": 1.0 - sq_err / sq_uniform if sq_uniform > 0 else float("nan"),
    }

@torch.no_grad()
def evaluate_value(network, samples, device, chunk_size=512):
    was_training = network.training
    network.eval()
    sq_err = sq_tgt = n = 0.0

    for start in range(0, len(samples), chunk_size):
        batch = samples[start:start + chunk_size]
        x = torch.as_tensor(
            np.stack([sample[0] for sample in batch]),
            dtype=torch.float32, device=device,
        )
        y = torch.as_tensor(
            np.array([sample[1] for sample in batch]),
            dtype=torch.float32, device=device,
        )
        pred = network(x)

        sq_err += ((pred - y) ** 2).sum().item()
        sq_tgt += (y ** 2).sum().item()
        n += len(y)

    network.train(was_training)
    mse = sq_err / n
    zero_mse = sq_tgt / n
    return {
        "mse": mse,
        "zero_baseline_mse": zero_mse,
        "skill_vs_zero": 1.0 - mse / zero_mse if zero_mse > 0 else float("nan"),
    }

def train_advantage_network(
    memory: ReservoirBuffer[TrainingSample],
    current_iteration: int,
    batch_size: int = 256,
    train_steps: int = 100,
    learning_rate: float = 1e-3,
    validation_size: int = 5000,
    network_size: list[int] = [128],
    min_lr_fraction: float = 0.1,
    device: str | torch.device | None = None,
) -> tuple[AdvantageNetwork, dict[str, list[float]]]:
    if len(memory) == 0:
        raise ValueError("Memory is empty. Cannot train advantage network.")
    if current_iteration <= 0:
        raise ValueError("Iteration must be a positive integer.")
    if batch_size <= 0 or train_steps <= 0:
        raise ValueError("Batch size and train steps must be positive integers.")

    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    network = AdvantageNetwork(
        network_size=network_size,
        zero_output_init=False
    ).to(device)
    optimizer = torch.optim.Adam(
        network.parameters(),
        lr=learning_rate,
    )

    weighted_losses = torch.empty(train_steps, device=device)
    per_action_mse = torch.empty(train_steps, device=device)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_steps, eta_min=learning_rate * min_lr_fraction,
    )

    indices = list(range(len(memory)))
    random.shuffle(indices)
    val_size = min(validation_size, len(memory) // 10)
    val_samples = [memory.buffer[i] for i in indices[:val_size]]
    train_pool = [memory.buffer[i] for i in indices[val_size:]]

    # network.train()
    effective_batch_size = min(batch_size, len(train_pool))
    for i in range(train_steps):
        samples = random.sample(train_pool, effective_batch_size)

        inputs = np.concatenate(
            [encode_training_sample(sample) for sample in samples],
            axis=0,
        )
        targets = np.concatenate(
            [sample.targets for sample in samples],
            axis=0,
        )
        action_counts = [
            len(sample.actions_masks) for sample in samples
        ]

        x = torch.as_tensor(inputs, dtype=torch.float32, device=device)
        y = torch.as_tensor(targets, dtype=torch.float32, device=device)

        predictions = network(x)

        prediction_groups = torch.split(predictions, action_counts)
        target_groups = torch.split(y, action_counts)

        sample_losses = torch.stack([
            torch.sum((pred - target) ** 2)
            for pred, target in zip(prediction_groups, target_groups)
        ])

        weights = torch.tensor(
            [
                2.0 * sample.iteration / current_iteration
                for sample in samples
            ],
            dtype=torch.float32,
            device=device,
        )

        loss = torch.mean(weights * sample_losses)
        weighted_losses[i] = loss.detach()
        per_action_mse[i] = torch.mean((predictions - y) ** 2).detach()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

    network.eval()

    metrics = {
        "weighted_loss": weighted_losses.cpu().tolist(),
        "per_action_mse": per_action_mse.cpu().tolist(),
        "validation": evaluate_advantage(network, val_samples, device) if val_samples else None,
    }

    return network, metrics
    
def train_strategy_network(
    memory: ReservoirBuffer[TrainingSample],
    final_iteration: int,
    batch_size: int = 256,
    train_steps: int = 100,
    learning_rate: float = 1e-3,
    network_size: list[int] = [128],
    validation_size: int = 10_000,
    eval_every: int = 1000,
    min_lr_fraction: float = 0.1,
    max_iteration: int | None = None,
    device: str | torch.device | None = None,
) -> tuple[StrategyNetwork, dict[str, list[float]]]:
    if len(memory) == 0:
        raise ValueError("Cannot train from an empty memory")

    if final_iteration <= 0:
        raise ValueError("Iteration must be positive")

    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    network = StrategyNetwork(
        network_size=network_size
    ).to(device)
    optimizer = torch.optim.Adam(
        network.parameters(),
        lr=learning_rate,
    )

    weighted_losses = torch.empty(train_steps, device=device)
    per_action_mse = torch.empty(train_steps, device=device)

    pool = memory.buffer
    if max_iteration is not None:
        pool = [s for s in pool if s.iteration <= max_iteration]
        final_iteration = max_iteration
    if not pool:
        raise ValueError("No samples at or below max_iteration")

    indices = list(range(len(pool)))
    random.shuffle(indices)
    val_size = min(validation_size, len(pool) // 10)
    val_samples = [pool[i] for i in indices[:val_size]]
    train_pool = [pool[i] for i in indices[val_size:]]

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_steps, eta_min=learning_rate * min_lr_fraction,
    )

    effective_batch_size = min(batch_size, len(train_pool))
    validation_curve = []

    for i in range(train_steps):
        samples = random.sample(train_pool, effective_batch_size)

        inputs = np.concatenate(
            [encode_training_sample(sample) for sample in samples],
            axis=0,
        )

        targets = np.concatenate(
            [sample.targets for sample in samples],
            axis=0,
        )

        action_counts = [
            len(sample.actions_masks) for sample in samples
        ]

        x = torch.as_tensor(inputs, dtype=torch.float32, device=device)
        y = torch.as_tensor(targets, dtype=torch.float32, device=device)

        # Predict logits for all candidate actions.
        logits = network(x)

        logit_groups = torch.split(logits, action_counts)
        target_groups = torch.split(y, action_counts)

        # Normalise separately for each information set.
        policy_groups = [
            torch.softmax(group, dim=0)
            for group in logit_groups
        ]

        # Sum squared errors over actions per information set.
        sample_losses = torch.stack([
            torch.sum((policy - target) ** 2)
            for policy, target in zip(policy_groups, target_groups)
        ])

        weights = torch.tensor(
            [
                2.0 * sample.iteration / final_iteration
                for sample in samples
            ],
            dtype=torch.float32,
            device=device,
        )

        loss = torch.mean(weights * sample_losses)

        weighted_losses[i] = loss.detach()
        per_action_mse[i] = torch.mean((torch.cat(policy_groups) - y) ** 2).detach()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        if val_samples and ((i + 1) % eval_every == 0 or i + 1 == train_steps):
            result = evaluate_strategy(network, val_samples, device)
            validation_curve.append({"step": i + 1, **result})
            print(f"    step {i + 1}: val mse {result['mse']:.5f}, "
                  f"skill {result['skill_vs_uniform']:.3f}, "
                  f"lr {scheduler.get_last_lr()[0]:.2e}")

    network.eval()

    metrics = {
        "weighted_loss": weighted_losses.cpu().tolist(),
        "per_action_mse": per_action_mse.cpu().tolist(),
        "validation_curve": validation_curve,
    }

    return network, metrics

def train_value_network(
    value_samples: list[tuple[np.ndarray, float]],
    batch_size: int = 256,
    train_steps: int = 100,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    validation_size: int = 5000,
    network_size: list[int] = [128],
    min_lr_fraction: float = 0.1,
    device: str | torch.device | None = None,
) -> tuple[ValueNetwork, dict[str, list[float]]]:
    if len(value_samples) == 0:
        raise ValueError("Samples is empty. Cannot train value network.")
    if batch_size <= 0 or train_steps <= 0:
        raise ValueError("Batch size and train steps must be positive integers.")

    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    network = ValueNetwork(
        network_size=network_size,
    ).to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    losses = torch.empty(train_steps, device=device)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_steps, eta_min=learning_rate * min_lr_fraction,
    )

    indices = list(range(len(value_samples)))
    random.shuffle(indices)
    val_size = min(validation_size, len(value_samples) // 10)
    val_samples = [value_samples[i] for i in indices[:val_size]]
    train_pool = [value_samples[i] for i in indices[val_size:]]
    
    effective_batch_size = min(batch_size, len(train_pool))
    for i in range(train_steps):
        samples = random.sample(train_pool, effective_batch_size)

        inputs = np.stack(
            [sample[0] for sample in samples],
            axis=0,
        )
        targets = np.array(
            [sample[1] for sample in samples],
            dtype=np.float32,
        )

        x = torch.as_tensor(inputs, dtype=torch.float32, device=device)
        y = torch.as_tensor(targets, dtype=torch.float32, device=device)

        predictions = network(x)

        loss = torch.mean((predictions - y) ** 2)
        losses[i] = loss.detach()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

    network.eval()

    metrics = {
        "train_mse": losses.cpu().tolist(),
        "validation": evaluate_value(network, val_samples, device) if val_samples else None,
    }

    return network, metrics
