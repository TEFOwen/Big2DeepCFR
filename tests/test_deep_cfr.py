import torch

from deepcfr.training.deep_cfr import train_deep_cfr

def test_deep_cfr():
    strategy_network, advantage_networks, advantage_memories, strategy_memory, _, history = (
        train_deep_cfr(
            deck_mask=0xFFF,
            n_cards=3,
            num_iterations=2,
            traversals_per_player=1,
            memory_capacity=10_000,
            advantage_batch_size=16,
            advantage_train_steps=5,
            strategy_batch_size=16,
            strategy_train_steps=5,
        )
    )

    assert len(advantage_networks) == 2
    assert all(len(memory) > 0 for memory in advantage_memories)
    assert len(strategy_memory) > 0
    assert len(history) == 4

    for network in advantage_networks:
        assert all(
            torch.isfinite(parameter).all()
            for parameter in network.parameters()
        )

    assert strategy_network is not None

    for parameter in strategy_network.parameters():
        assert torch.isfinite(parameter).all()

    print("\nDeep CFR training test passed!")

if __name__ == "__main__":
    test_deep_cfr()