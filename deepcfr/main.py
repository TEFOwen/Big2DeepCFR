import random
import big2
import torch
import pathlib
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import pickle

from deepcfr.agent import DeepCFRAgent
from deepcfr.networks.advantage import AdvantageNetwork
from deepcfr.networks.strategy import StrategyNetwork
from deepcfr.rollout import action_difference_check, make_strategy_policy, rollout_check, uniform_policy
from deepcfr.training.deep_cfr import generate_value_samples, train_deep_cfr
from deepcfr.training.learn import train_strategy_network, train_value_network
from deepcfr.training.reservoir import ReservoirBuffer, TrainingSample
from deepcfr.training.strategy import get_strategy


def simulate_games(num_games, deck_mask, n_cards, agent1, agent2):
        wins = [0, 0]
        half_way = num_games // 2
        for i in tqdm(range(num_games)):
            game = big2.Game(deck_mask, n_cards)
    
            while True:
                snapshot = game.snapshot()

                winner = snapshot[1]
                if winner is not None:
                    if i < half_way:
                        wins[winner] += 1
                    if i >= half_way:
                        wins[1 - winner] += 1
                    break
    
                current_player = snapshot[0]
                if i >= half_way:
                    current_player = 1 - current_player
    
                if current_player == 0:
                    action = agent1(game)
                else:
                    action = agent2(game)
    
                game.step(action)

        return wins

def load_weights(model_path, device):
    if not pathlib.Path(model_path).exists():
        raise FileNotFoundError(f"Network file not found: {model_path}")
    strategy_weights = torch.load(model_path, map_location=device, weights_only=True)

    sizes = []
    for key in strategy_weights.keys():
        if "weight" in key:
            sizes.append(strategy_weights[key].shape)

    print("Loaded network weights with the following layer sizes:")
    for i, size in enumerate(sizes):
        print(f"  Layer {i}: {size}")

    network_size = [size[0] for size in sizes[:-1]]
    print(f"Derived network size: {network_size}")

    return strategy_weights, network_size

def load_strategy_network(model_path, device):
    strategy_weights, network_size = load_weights(model_path, device)

    strategy_network = StrategyNetwork(network_size=network_size)
    strategy_network.load_state_dict(strategy_weights)
    
    strategy_network.to(device)

    return strategy_network

def load_advantage_network(model_path, device):
    advantage_weights, network_size = load_weights(model_path, device)

    advantage_network = AdvantageNetwork(network_size=network_size)
    advantage_network.load_state_dict(advantage_weights)

    advantage_network.to(device)
    
    return advantage_network

def cards_to_string(card_mask):
    if card_mask == None:
        return "Pass"
    cards = []
    for i in range(deck_size):
        if card_mask & (1 << i):
            rank = (i // 4) + 3
            suit = ["♦", "♣", "♥", "♠"][i % 4]
            cards.append(f"{rank}{suit}")
    return " ".join(cards)

def show_deep_cfr_vs_greedy(deck_mask, n_cards, cfr_agent):
    greedy_agent = big2.GreedyAgent()

    while True:
        print(f"\n{'*' * 20}")
        print("New game")
        print(f"{'*' * 20}")
        game = big2.Game(deck_mask, n_cards)
        while True:
            snapshot = game.snapshot()
            winner = snapshot[1]
            if winner is not None:
                print(f"*** Game over! Winner: {["DeepCFR", "Greedy"][winner]} ***")
                print("Press Enter to start a new game...", end="")
                input()
                break

            current_player = snapshot[0]
            legal_actions = snapshot[7]
            if current_player == 0:
                print(f"\nDeep CFR agent's turn")
                print(f"Current hand: {cards_to_string(snapshot[2])}")

                if snapshot[6] is not None:
                    print(f"Required card: {cards_to_string(1 << snapshot[6])}")
                else:
                    print(f"Last play: {cards_to_string(snapshot[5])}")
                print(f"Greedy has {snapshot[3]} cards left")

                distr = cfr_agent.action_probabilities(snapshot).cpu().numpy()
                selected_action = cfr_agent.select_action(snapshot)

                print("Legal actions:")
                for i, action in enumerate(legal_actions):
                    action_str = cards_to_string(action)
                    print(f"  Action: {action_str}{' ' * (20 - len(action_str))}Probability: {distr[i]:.4f}\t|{'-' * int(distr[i] * 10)}{' ' * int((1.0 - distr[i]) * 10)}|{'<' if i == selected_action else ' '}")
                print("Press Enter to continue...", end="")
                input()

                game.step(selected_action)
            else:
                action = greedy_agent.select_action(game)
                print(f"\nGreedy agent plays: {cards_to_string(legal_actions[action])}")
                game.step(action)

def evaluate_strategy_training(strategy_memory, final_iterations, batch_size, train_steps, network_size, max_iterations, device):
    for max_iteration in max_iterations:
        network_path = folder_path / f"strategy_network_max_iter_{max_iteration}.pth"

        if network_path.exists():
            print(f"Loading strategy network from {network_path}...")
            network = load_strategy_network(network_path, device)
        else:
            print(f"Training strategy network for max_iteration={max_iteration}...")
            network, _ = train_strategy_network(
                memory=strategy_memory,
                final_iteration=final_iterations,
                batch_size=batch_size,
                train_steps=train_steps,
                network_size=network_size,
                device=device,
                max_iteration=max_iteration,
                eval_every=999999999999, # never eval
            )
            torch.save(network.state_dict(), network_path)

        greedy = big2.GreedyAgent()
        cfr = DeepCFRAgent(network, device=device)

        wins = simulate_games(N_GAMES, deck_mask, n_cards, lambda g: cfr.select_action(g.snapshot()), greedy.select_action)
        print(f"Deep CFR agent win rate across {N_GAMES} games (max_iteration={max_iteration}): {wins[0] / N_GAMES:.2%} (Deep CFR), {wins[1] / N_GAMES:.2%} (Greedy)")
    
deck_size = 20
n_cards = 5
N_GAMES = 10000 # Number of games to play for evaluation
version = 3
should_evaluate_strategy_training = False
deck_mask = (1 << deck_size) - 1
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
"""
folder_path = pathlib.Path(f"models/deep_cfr_{deck_size}_{n_cards}_v{version}")
advantage_networks = []
for i in range(2):
    advantage_networks.append(load_advantage_network(folder_path / f"advantage_network_player_{i}.pth", device))
print("Generating samples...")
samples = generate_value_samples(deck_mask, n_cards, advantage_networks, n_games=10000, device=device, epsilon=0.01)
print(len(samples), "samples generated.")
print("Training value network...")
value_network, metrics = train_value_network(
    samples,
    batch_size=256,
    train_steps=3000,
    validation_size=2000,
    network_size=[256, 256],
    device=device,
)

print("Validation metrics:", metrics["validation"])
print("MSE tail:", np.mean(metrics["train_mse"][-100:]))
plt.figure(figsize=(16, 9))
plt.plot(metrics["train_mse"])
plt.xlabel("Training Step")
plt.ylabel("MSE (log)")
plt.title("Value Network Training MSE Over Time")
plt.yscale("log")
plt.grid()
plt.show()

print("Making policy for rollout checks...")
# policy_device = torch.device("cpu")
# for net in advantage_networks:
#     net.to(policy_device).eval()
policy = make_strategy_policy(advantage_networks, device=device, epsilon=0.01)
print("Performing rollout checks...")

rollout_check(
    value_network=value_network,
    deck_mask=deck_mask,
    n_cards=n_cards,
    policy=policy,
    device=device,
    n_positions=200,
    n_rollouts=100,
)

action_difference_check(
    value_network=value_network,
    deck_mask=deck_mask,
    n_cards=n_cards,
    policy=policy,
    device=device,
    n_states=150,
    n_rollouts=50,
)

exit()
"""
if version is not None:
    folder_path = pathlib.Path(f"models/deep_cfr_{deck_size}_{n_cards}_v{version}")

    memory_path = folder_path / "strategy_memory.pkl"
    if should_evaluate_strategy_training and pathlib.Path(memory_path).exists():
        print(f"Loading strategy memory from {memory_path}...")
        with open(memory_path, "rb") as f:
            strategy_memory = pickle.load(f)

        evaluate_strategy_training(
            strategy_memory, 
            final_iterations=200,
            batch_size=256,
            train_steps=20_000,
            network_size=[512, 256, 256],
            max_iterations=[50, 100, 150],
            device=device,
        )

    model_path = folder_path / "strategy_network.pth"

    strategy_network = load_strategy_network(model_path, device)
    
    cfr = DeepCFRAgent(strategy_network, device=device)

    show_deep_cfr_vs_greedy(deck_mask, n_cards, cfr)

    print("Loaded Deep CFR strategy network and initialized agents.")
    print("Evaluating Deep CFR agent against Greedy agent...")

    greedy = big2.GreedyAgent()

    wins = simulate_games(N_GAMES, deck_mask, n_cards, lambda g: cfr.select_action(g.snapshot()), greedy.select_action)
    print(f"Deep CFR agent win rate across {N_GAMES} games: {wins[0] / N_GAMES:.2%} (Deep CFR), {wins[1] / N_GAMES:.2%} (Greedy)")
else:
    strategy_network, advantage_networks, _, strategy_memory, strategy_metrics, history = train_deep_cfr(
        deck_mask=deck_mask,
        n_cards=n_cards,
        num_iterations=20,
        traversals_per_player=100,
        memory_capacity=2_000_000,
        advantage_batch_size=128,
        advantage_train_steps=1500,
        strategy_batch_size=256,
        strategy_train_steps=20_000,
        advantage_network_size=[256, 256],
        strategy_network_size=[512, 256, 256],
    )

    model_stem = f"models\\deep_cfr_{deck_size}_{n_cards}_"
    version = 1
    dir_path = pathlib.Path(f"{model_stem}v{version}")
    while dir_path.exists():
        version += 1
        dir_path = pathlib.Path(f"{model_stem}v{version}")

    dir_path.mkdir(parents=True, exist_ok=False)
    model_file = dir_path / "strategy_network.pth"
    torch.save(strategy_network.state_dict(), model_file)
    print(f"Saved strategy network to {model_file}")

    for i in range(2):
        model_file = dir_path / f"advantage_network_player_{i}.pth"
        torch.save(advantage_networks[i].state_dict(), model_file)

    pickle_file = dir_path / "strategy_memory.pkl"
    with open(pickle_file, "wb") as f:
        pickle.dump(strategy_memory, f)

    agent = DeepCFRAgent(strategy_network)

    wins = simulate_games(N_GAMES, deck_mask, n_cards, lambda g: agent.select_action(g.snapshot()), lambda g: random.randrange(len(g.snapshot()[7])))
    print(f"Agent win rate across {N_GAMES} games against random agent: {wins[0] / N_GAMES:.2%}")

    for p in [0, 1]:
        plt.figure(figsize=(16, 9))
        plt.plot([h["adv_val_mse"] for h in history if h["player"] == p], label=f"Advantage Network Validation MSE (Player {p})")
        plt.plot([h["adv_zero_mse"] for h in history if h["player"] == p], label=f"Advantage Network Zero MSE (Player {p})")
        plt.xlabel("Training Iteration")
        plt.grid()
        plt.legend()
        plt.savefig(dir_path / f"advantage_network_validation_mse_player_{p}.png")

        plt.figure(figsize=(16, 9))
        plt.plot([h["adv_skill"] for h in history if h["player"] == p], label=f"Advantage Network Skill (Player {p})")
        plt.xlabel("Training Iteration")
        plt.grid()
        plt.legend()
        plt.savefig(dir_path / f"advantage_network_skill_player_{p}.png")
        

    strategy_loss = strategy_metrics["weighted_loss"]
    running_average_window = 50
    running_average = [np.mean(strategy_loss[max(0, i-running_average_window):i+1]) for i in range(len(strategy_loss))]
    plt.figure(figsize=(16, 9))
    plt.plot(strategy_loss, label="Loss")
    plt.plot(running_average, label=f"Loss (Running Average, window={running_average_window})")
    plt.xlabel("Training Step")
    plt.ylabel("Weighted Loss (log scale)")
    plt.title("Strategy Network Training Loss Over Time")
    plt.yscale("log")
    plt.legend()
    plt.grid()
    plt.savefig(dir_path / "strategy_network_training_loss.png")

    validation_curve = strategy_metrics["validation_curve"]
    plt.figure(figsize=(16, 9))
    plt.plot([v["step"] for v in validation_curve], [v["mse"] for v in validation_curve], label="Validation MSE")
    plt.plot([v["step"] for v in validation_curve], [v["uniform_baseline_mse"] for v in validation_curve], label="Uniform Baseline MSE")
    plt.xlabel("Training Step")
    plt.ylabel("MSE")
    plt.title("Strategy Network Validation Metrics Over Time")
    plt.legend()
    plt.grid()
    plt.savefig(dir_path / "strategy_network_validation_metrics.png")

    plt.figure(figsize=(16, 9))
    plt.plot([v["step"] for v in validation_curve], [v["skill_vs_uniform"] for v in validation_curve], label="Skill vs Uniform")
    plt.xlabel("Training Step")
    plt.ylabel("Skill")
    plt.title("Strategy Network Skill vs Uniform Over Time")
    plt.legend()
    plt.grid()
    plt.savefig(dir_path / "strategy_network_skill_vs_uniform.png")

    print(f"Saved training loss plots to {dir_path}")
