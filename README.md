# Big 2 Deep CFR

This is an attempt at using Deep CFR to develop an agent for the 2 player game Big 2. The game engine is written in rust for speed, and AI based agents are trained in Python/PyTorch, with the engine exposed using PyO3.

## Results

Win rates are measured over `10000` games or more, alternating seats. Greedy agent is the baseline to beat currently, as it is quick and reasonably strong, tending to have a 60%+ winrate against humans.

| Agent | Deck | vs Random Agent | vs Greedy Baseline |
|---|---|---|---|
| Greedy (simulated-annealing tuned, baseline) | full deck | 73.0% | - |
| Tabular MCCFR | 16 cards, 3 each | 70.1% | 53.0% |
| Deep CFR | 12 cards, 3 each | 69.3% | 49.1% |
| Deep CFR | 20 cards, 5 each | 79.7% | 49.2% |
| Deep CFR | 52 cards, 17 each | `in progress` | `in progress` |

## How it works

### Rust engine [Big2](https://github.com/TEFOwen/Big2)

 - Cards stored as 52-bit masks, giving fast legal-move generation for singles, pairs, trips and five-card poker hands
 - Five-card hands ranked with a precomputed lookup table embedded in the binary
 - Configurable deck and hand sizes, so smaller versions of the game can be used for fast experiments
 - A heuristic greedy agent whose weights were tuned with simulated annealing

### Tabular CFR baseline

 - Full-tree CFR+ and External Sampling Monte Carlo CFR, written in Rust
 - Information sets cut down from full histories to observations only, to save memory
 - Beat the greedy agent on a reduced deck but didn't generalise across deck sizes, which motivated moving to Deep CFR

### Deep CFR
- Observation encoding (209 features): own hand, played cards, current combination to beat, required opening card (52 bits each), plus the opponent's remaining card count
- Action-conditioned networks: each legal action is encoded as a 52-bit mask and scored together with the observation (261 inputs), which handles the large, variable-sized action space. A pass is the all-zero mask.
- Separate advantage networks for each player, plus a shared average-strategy network
- External-sampling traversal, regret matching, reservoir-sampled memories, and Linear-CFR iteration weighting (like in CFR+)
- Advantage networks are retrained from scratch each iteration, as in the original Deep CFR paper

## Requirements

Requires the `big2` library, found at [Big2](https://github.com/TEFOwen/Big2), Python 3.13 and PyTorch (CUDA preferred).

```bash
# From within vitual env
pip install maturin
<cd big2 && maturin develop --release> # Install rust engine to venv
python -m deepcfr.main
```

## Rules

This is a house variant: two players, the lowest card dealt opens, suits run ♦ < ♣ < ♥ < ♠, and pairs compare by rank only. Five-card hands rank straight < flush < full house < four of a kind < straight flush.
