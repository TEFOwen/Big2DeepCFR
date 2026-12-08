import torch

from deepcfr.encoding import encode_action_inputs
from deepcfr.networks.strategy import StrategyNetwork


class DeepCFRAgent:
    def __init__(
        self,
        strategy_network: StrategyNetwork,
        device: str | torch.device | None = None,
    ):
        self.network = strategy_network

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.network.to(self.device)
        self.network.eval()

    @torch.no_grad()
    def action_probabilities(self, snapshot) -> torch.Tensor:
        if snapshot[1] is not None:
            raise ValueError("Cannot select an action at a terminal state")

        inputs = torch.tensor(
            encode_action_inputs(snapshot),
            dtype=torch.float32,
            device=self.device,
        )

        logits = self.network(inputs)

        return torch.softmax(logits, dim=0)

    def select_action(self, snapshot) -> int:
        probabilities = self.action_probabilities(snapshot)

        return torch.multinomial(
            probabilities, num_samples=1
        ).item()