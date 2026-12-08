import torch

from deepcfr.encoding import encode_action_inputs

def regret_matching(advantages: torch.Tensor) -> torch.Tensor:
    """
    Convert action advantages into a probability distribution.
    
    Return uniform distribution over the best actions (equal and largest) if all advantages are non-positive.
    """
    if advantages.ndim != 1 or advantages.numel() == 0:
        raise ValueError("Expected a non empty 1D tensor")

    positive = torch.clamp(advantages.detach(), min=0.0)
    total = positive.sum()

    best = (advantages == advantages.max()).to(advantages.dtype)
    uniform_best = best / best.sum()

    return torch.where(total > 0.0, positive / total.clamp_min(torch.finfo(positive.dtype).tiny), uniform_best)

@torch.no_grad()
def get_strategy(snapshot, advantage_network, device) -> torch.Tensor:
    """Return the current strategy for a given snapshot and advantage network"""
    action_input = torch.tensor(
        encode_action_inputs(snapshot),
        dtype=torch.float32,
        device=device,
    )

    advantages = advantage_network(action_input)
    strategy = regret_matching(advantages)

    return strategy

if __name__ == "__main__":
    # All zero: uniform distribution
    x = torch.tensor([0.0, 0.0, 0.0])
    p = regret_matching(x)
    assert torch.allclose(p, torch.tensor([1./3., 1./3., 1./3.]))

    # Negative values are ignored
    x = torch.tensor([1.0, -2.0, 3.0])
    p = regret_matching(x)
    assert torch.allclose(p, torch.tensor([0.25, 0.0, 0.75]))

    # All negative: uniform distribution
    x = torch.tensor([-1.0, -2.0, -3.0])
    p = regret_matching(x)
    assert torch.allclose(p, torch.tensor([1., 0., 0.]))

    assert torch.isclose(p.sum(), torch.tensor(1.0))

    print("All tests passed")
