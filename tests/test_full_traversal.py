import torch
import big2
import numpy as np

from deepcfr.encoding import encode_training_sample
from deepcfr.networks.advantage import AdvantageNetwork
from deepcfr.training.reservoir import ReservoirBuffer
from deepcfr.training.traversal import traverse

def test_full_traversal():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    deck_mask = 0xFFF
    n_cards = 3

    networks = [
        AdvantageNetwork().to(device),
        AdvantageNetwork().to(device)
    ]

    advantage_memory = ReservoirBuffer(100_000)
    strategy_memory = ReservoirBuffer(100_000)

    for traverser in range(2):
        game = big2.Game(deck_mask, n_cards)

        value = traverse(
            game,
            traverser,
            iteration=1,
            advantage_networks=networks,
            advantage_memory=advantage_memory,
            strategy_memory=strategy_memory,
        )

        print(f"Player {traverser} value: {value}")

        assert -1.0 <= value <= 1.0

        print("Advantage samples:", advantage_memory.seen)
        print("Strategy samples:", strategy_memory.seen)

    assert advantage_memory.seen > 0
    assert strategy_memory.seen > 0

    for sample in advantage_memory.buffer:
        inputs = encode_training_sample(sample)

        assert inputs.shape == (len(sample.actions_masks), 261)
        assert inputs.dtype == np.float32
        assert np.isfinite(inputs).all()

    print("All tests passed")

if __name__ == "__main__":
    test_full_traversal()
