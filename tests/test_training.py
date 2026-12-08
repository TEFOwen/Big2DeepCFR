import torch
import big2

from deepcfr.networks.advantage import AdvantageNetwork
from deepcfr.training.learn import train_advantage_network
from deepcfr.training.reservoir import ReservoirBuffer
from deepcfr.training.traversal import traverse
from deepcfr.encoding import encode_action_inputs

def test_training():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    memory = ReservoirBuffer(100_000)

    # Generate some real training samples.
    game = big2.Game(0xFFF, 3)

    networks = [
        AdvantageNetwork().to(device),
        AdvantageNetwork().to(device),
    ]

    traverse(
        game,
        traverser=0,
        iteration=1,
        advantage_networks=networks,
        advantage_memory=memory,
        strategy_memory=ReservoirBuffer(100_000),
    )

    assert len(memory) > 0

    network = train_advantage_network(
        memory,
        current_iteration=1,
        batch_size=16,
        train_steps=5,
        device=device,
    )

    # Check that the trained network produces finite predictions.
    game = big2.Game(0xFFF, 3)
    snapshot = game.snapshot()

    inputs = torch.tensor(
        encode_action_inputs(snapshot),
        dtype=torch.float32,
        device=device,
    )

    network.eval()

    with torch.no_grad():
        predictions = network(inputs)

    assert predictions.shape == (len(snapshot[7]),)
    assert torch.isfinite(predictions).all()

    print("Training test passed!")

if __name__ == "__main__":
    test_training()