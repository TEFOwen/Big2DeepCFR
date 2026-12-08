### CLAUDE GENERATED ###

import random

import numpy as np
import torch
import big2

from deepcfr.encoding import encode_value_inputs, mask_to_vector
from deepcfr.training.strategy import get_strategy


# ---------------------------------------------------------------- policies

def uniform_policy(game, snapshot) -> int:
    return random.randrange(len(snapshot[7]))


def make_strategy_policy(advantage_networks, device, epsilon: float = 0.0):
    """pi = regret matching on the advantage networks, optionally epsilon-mixed."""
    def policy(game, snapshot) -> int:
        strategy = get_strategy(snapshot, advantage_networks[snapshot[0]], device)
        if epsilon > 0.0:
            strategy = (1 - epsilon) * strategy + epsilon / len(strategy)
        return torch.multinomial(strategy, num_samples=1).item()
    return policy


# ---------------------------------------------------------------- sampling

def sample_positions(deck_mask, n_cards, n_positions, policy):
    """
    Same roll-in scheme as generate_value_samples. At the switch step, take the
    position and pick an action uniformly, since ESCHER queries Q for all actions.

    Returns a list of (game, action_index, mover, row).
    """
    positions = []

    while len(positions) < n_positions:
        game = big2.Game(deck_mask, n_cards)
        rollin_player = random.choice([0, 1])
        switch = random.randrange(0, 2 * n_cards)

        step = 0
        while True:
            snapshot = game.snapshot()
            if snapshot[1] is not None:
                break  # game ended before the switch: skip it

            mover = snapshot[0]

            if step == switch:
                action_index = random.randrange(len(snapshot[7]))
                opponent_hand = game.hands()[1 - mover]
                row = np.asarray(
                    encode_value_inputs(snapshot, opponent_hand)
                    + mask_to_vector(snapshot[7][action_index]),
                    dtype=np.float32,
                )
                positions.append((game.clone(), action_index, mover, row))
                break

            if mover == rollin_player:
                action_index = random.randrange(len(snapshot[7]))
            else:
                action_index = policy(game, snapshot)

            game.step(action_index)
            step += 1

    return positions


def rollout_value(game, action_index, mover, policy, n_rollouts) -> float:
    """Monte Carlo estimate of q(h, a) for the mover under `policy`."""
    total = 0
    for _ in range(n_rollouts):
        g = game.clone()
        g.step(action_index)
        while True:
            snapshot = g.snapshot()
            if snapshot[1] is not None:
                break
            g.step(policy(g, snapshot))
        total += 1 if snapshot[1] == mover else -1
    return total / n_rollouts


# ---------------------------------------------------------------- the check

@torch.no_grad()
def rollout_check(
    value_network,
    deck_mask,
    n_cards,
    policy=uniform_policy,
    n_positions=200,
    n_rollouts=200,
    device="cpu",
    n_bins=8,
):
    positions = sample_positions(deck_mask, n_cards, n_positions, policy)

    value_network.eval()
    x = torch.as_tensor(np.stack([p[3] for p in positions]), dtype=torch.float32, device=device)
    q = value_network(x).cpu().numpy()

    mc = np.array([
        rollout_value(game, action_index, mover, policy, n_rollouts)
        for game, action_index, mover, _ in positions
    ])

    # Variance of each MC estimate for +-1 outcomes: (1 - mc^2) / (R - 1), unbiased.
    mc_var = (1.0 - mc ** 2) / (n_rollouts - 1)

    raw_mse = np.mean((q - mc) ** 2)
    corrected_mse = np.mean((q - mc) ** 2 - mc_var)  # estimate of E[(q - v)^2]
    ceiling_skill = np.mean(mc ** 2 - mc_var)        # estimate of E[v^2], best achievable skill
    correlation = np.corrcoef(q, mc)[0, 1]

    print(f"Positions: {n_positions}, rollouts each: {n_rollouts}")
    print(f"Raw MSE(Q, MC):        {raw_mse:.4f}")
    print(f"Corrected MSE(Q, v):   {corrected_mse:.4f}  (RMSE {np.sqrt(max(corrected_mse, 0)):.3f})")
    print(f"Correlation(Q, MC):    {correlation:.3f}")
    print(f"Ceiling skill (E[v^2]): {ceiling_skill:.3f}")

    print("\nCalibration (Q bin -> mean Q vs mean MC):")
    edges = np.linspace(-1, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (q >= lo) & (q < hi) if hi < 1 else (q >= lo) & (q <= hi)
        if mask.sum() == 0:
            continue
        print(f"  [{lo:+.2f}, {hi:+.2f}): n={mask.sum():3d}  "
              f"Q={q[mask].mean():+.3f}  MC={mc[mask].mean():+.3f}")

    return {
        "q": q,
        "mc": mc,
        "corrected_mse": corrected_mse,
        "ceiling_skill": ceiling_skill,
        "correlation": correlation,
    }

def sample_states(deck_mask, n_cards, n_states, policy):
    """
    Same roll-in scheme as before, but returns the whole decision point at the
    switch step (all legal actions). States with a single legal action are
    skipped, since they have no action differences to compare.

    Returns a list of (game, mover, snapshot, opponent_hand).
    """
    states = []

    while len(states) < n_states:
        game = big2.Game(deck_mask, n_cards)
        rollin_player = random.choice([0, 1])
        switch = random.randrange(0, 2 * n_cards)

        step = 0
        while True:
            snapshot = game.snapshot()
            if snapshot[1] is not None:
                break

            mover = snapshot[0]

            if step == switch:
                if len(snapshot[7]) > 1:
                    opponent_hand = game.hands()[1 - mover]
                    states.append((game.clone(), mover, snapshot, opponent_hand))
                break

            if mover == rollin_player:
                action_index = random.randrange(len(snapshot[7]))
            else:
                action_index = policy(game, snapshot)

            game.step(action_index)
            step += 1

    return states


@torch.no_grad()
def action_difference_check(
    value_network,
    deck_mask,
    n_cards,
    policy=uniform_policy,
    n_states=50,
    n_rollouts=200,
    device="cpu",
):
    states = sample_states(deck_mask, n_cards, n_states, policy)
    value_network.eval()

    sq_err = []          # (q_c - mc_c)^2 per action
    noise = []           # variance of mc_c per action (to subtract)
    spread = []          # mc_c^2 per action, for the baseline
    q_centred_all = []
    mc_centred_all = []
    best_match = 0
    choice_regret = []   # mc[best by mc] - mc[best by Q]
    n_actions_total = 0

    for game, mover, snapshot, opponent_hand in states:
        state_features = encode_value_inputs(snapshot, opponent_hand)
        rows = np.stack([
            np.asarray(state_features + mask_to_vector(mask), dtype=np.float32)
            for mask in snapshot[7]
        ])

        q = value_network(
            torch.as_tensor(rows, dtype=torch.float32, device=device)
        ).cpu().numpy()

        mc = np.array([
            rollout_value(game, a, mover, policy, n_rollouts)
            for a in range(len(snapshot[7]))
        ])
        var = (1.0 - mc ** 2) / (n_rollouts - 1)

        k = len(mc)
        q_c = q - q.mean()
        mc_c = mc - mc.mean()

        # Var(mc_a - mean(mc)) for independent estimates.
        var_c = var * (1 - 2 / k) + var.sum() / k ** 2

        sq_err.extend((q_c - mc_c) ** 2)
        noise.extend(var_c)
        spread.extend(mc_c ** 2)
        q_centred_all.extend(q_c)
        mc_centred_all.extend(mc_c)

        best_q = int(np.argmax(q))
        best_mc = int(np.argmax(mc))
        best_match += best_q == best_mc
        choice_regret.append(mc[best_mc] - mc[best_q])
        n_actions_total += k

    sq_err = np.array(sq_err)
    noise = np.array(noise)
    spread = np.array(spread)

    corrected_mse = np.mean(sq_err - noise)        # E[(q_c - v_c)^2]
    true_spread = np.mean(spread - noise)          # E[v_c^2]: how much actions differ
    difference_skill = 1.0 - corrected_mse / true_spread
    correlation = np.corrcoef(q_centred_all, mc_centred_all)[0, 1]

    print(f"States: {n_states}, actions: {n_actions_total} "
          f"(avg {n_actions_total / n_states:.1f}), rollouts each: {n_rollouts}")
    print(f"Corrected MSE of centred values:  {corrected_mse:.4f}  "
          f"(RMSE {np.sqrt(max(corrected_mse, 0)):.3f})")
    print(f"True spread of centred values:    {true_spread:.4f}  "
          f"(RMS {np.sqrt(max(true_spread, 0)):.3f})")
    print(f"Difference skill:                 {difference_skill:.3f}")
    print(f"Correlation of centred values:    {correlation:.3f}")
    print(f"Best-action agreement:            {best_match / n_states:.1%}")
    print(f"Mean value lost by Q's best pick: {np.mean(choice_regret):.4f} "
          f"(MC noise per estimate ~{np.sqrt(np.mean(noise)):.3f})")

    return {
        "corrected_mse": corrected_mse,
        "true_spread": true_spread,
        "difference_skill": difference_skill,
        "correlation": correlation,
        "best_action_agreement": best_match / n_states,
        "choice_regret": np.array(choice_regret),
    }