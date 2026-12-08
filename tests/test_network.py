import torch
import big2

from deepcfr.encoding import encode_action_inputs
from deepcfr.networks.advantage import AdvantageNetwork

def test_network():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    game = big2.Game((1 << 52) - 1, 13)
    snapshot = game.snapshot()

    inputs = encode_action_inputs(snapshot)

    x = torch.tensor(inputs, dtype=torch.float32, device=device)
    network = AdvantageNetwork().to(device)

    with torch.no_grad():
        advantages = network(x)

    print("Device:", device)
    print("Input shape:", x.shape)
    print("Output shape:", advantages.shape)
    print("Advantages:", advantages)

    assert x.shape == (len(snapshot[7]), 261)
    assert advantages.shape == (len(snapshot[7]),)
    assert torch.all(advantages == 0.0), "Initial advantages should be zero"
