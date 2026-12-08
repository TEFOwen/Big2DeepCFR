import torch
import big2

from deepcfr.encoding import encode_action_inputs
from deepcfr.networks.strategy import StrategyNetwork
from deepcfr.training.deep_cfr import train_deep_cfr
from deepcfr.training.learn import train_strategy_network


def test_strategy_training():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Generate a small amount of genuine strategy training data.
    _, _, _, strategy_memory, _, _ = train_deep_cfr(
        deck_mask=0xFFF,
        n_cards=3,
        num_iterations=2,
        traversals_per_player=2,
        memory_capacity=10_000,
        advantage_batch_size=16,
        advantage_train_steps=5,
    )

    network = train_strategy_network(
        memory=strategy_memory,
        final_iteration=2,
        batch_size=16,
        train_steps=5,
        device=device,
    )

    # Check that it produces valid action probabilities.
    game = big2.Game(0xFFF, 3)
    snapshot = game.snapshot()

    inputs = torch.tensor(
        encode_action_inputs(snapshot),
        dtype=torch.float32,
        device=device,
    )

    network.eval()

    with torch.no_grad():
        logits = network(inputs)
        probabilities = torch.softmax(logits, dim=0)

    assert probabilities.shape == (len(snapshot[7]),)
    assert torch.isfinite(probabilities).all()
    assert torch.all(probabilities >= 0)
    assert torch.isclose(probabilities.sum(), torch.tensor(1.0, device=device))

    print("Strategy training test passed!")
    print("Action probabilities:", probabilities.cpu().tolist())

if __name__ == "__main__":
    test_strategy_training()