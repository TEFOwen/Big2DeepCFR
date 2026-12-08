import torch
from torch import nn

class StrategyNetwork(nn.Module):
    def __init__(
        self,
        input_size: int = 261,
        network_size: list[int] = [128],
    ):
        assert len(network_size) > 0, "network_size must contain at least one hidden layer size."
        super().__init__()

        layers = [nn.Linear(input_size, network_size[0]), nn.ReLU()]

        last_hidden_size = network_size[0]
        for size in network_size[1:]:
            layers.extend([nn.Linear(last_hidden_size, size), nn.ReLU()])
            last_hidden_size = size

        layers.append(nn.Linear(last_hidden_size, 1))

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)
