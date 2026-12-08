import torch
import big2

from deepcfr.agent import DeepCFRAgent
from deepcfr.networks.strategy import StrategyNetwork

def test_agent():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    network = StrategyNetwork().to(device)
    agent = DeepCFRAgent(network)

    game = big2.Game(0xFFF, 3)
    snapshot = game.snapshot()

    probabilities = agent.action_probabilities(snapshot)
    action_index = agent.select_action(snapshot)

    assert probabilities.shape == (len(snapshot[7]),)
    assert torch.isfinite(probabilities).all()
    assert torch.all(probabilities >= 0)
    assert torch.isclose(
        probabilities.sum(),
        torch.tensor(1.0, device=device),
    )

    assert 0 <= action_index < len(snapshot[7])

    print("Probabilities:", probabilities.cpu().tolist())
    print("Selected action:", snapshot[7][action_index])
    print("Agent test passed!")

if __name__ == "__main__":
    test_agent()
