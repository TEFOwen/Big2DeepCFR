import numpy as np

def mask_to_vector(mask: int | None) -> list[float]:
    """Convert a 52-bit card mask to a binary vector"""
    if mask is None:
        return [0.0] * 52
    return [1.0 if mask & (1 << i) else 0.0 for i in range(52)]

def encode_observation(snapshot) -> list[float]:
    """Convert the observation portion of a Game.snapshot() into 209 features"""
    result = []
    result.extend(mask_to_vector(snapshot[2]))  # player hand
    result.extend(mask_to_vector(snapshot[4]))  # played cards
    result.extend(mask_to_vector(snapshot[5]))  # current played cards
    result.extend([1.0 if i == snapshot[6] else 0.0 for i in range(52)])  # required card

    opponent_count = snapshot[3]
    initial_hand_size = (
        snapshot[2].bit_count()
         + opponent_count
         + snapshot[4].bit_count()
    ) // 2
    result.append(opponent_count / initial_hand_size)

    assert len(result) == 209

    return result

def encode_value_inputs(snapshot, opponent_hand) -> list[float]:
    """Convert a snapshot and an opponent's hand into 261 features"""
    result = []
    result.extend(mask_to_vector(snapshot[2])) # player hand
    result.extend(mask_to_vector(opponent_hand)) # opponent hand
    result.extend(mask_to_vector(snapshot[4])) # played cards
    result.extend(mask_to_vector(snapshot[5])) # current played cards
    result.extend([1.0 if i == snapshot[6] else 0.0 for i in range(52)]) # required card

    opponent_count = snapshot[3]
    initial_hand_size = (
        snapshot[2].bit_count()
            + opponent_count
            + snapshot[4].bit_count()
    ) // 2
    result.append(opponent_count / initial_hand_size)

    assert len(result) == 261

    return result

def encode_actions(actions: list[int | None]) -> list[float]:
    """Convert a list of legal action masks into 52-bit binary vectors"""
    return [mask_to_vector(mask) if mask is not None else [0.0] * 52 for mask in actions]

def encode_action_inputs(snapshot) -> list[list[float]]:
    """Return one 261-d vector for each action"""
    observation = encode_observation(snapshot)
    return [observation + mask_to_vector(mask) for mask in snapshot[7]]

def encode_value_action_inputs(snapshot, opponent_hand) -> list[list[float]]:
    """Return one 313-d vector for each action"""
    observation = encode_value_inputs(snapshot, opponent_hand)
    return [observation + mask_to_vector(mask) for mask in snapshot[7]]

def encode_training_sample(sample) -> np.ndarray:
    """
    Convert a stored training sample into one 261-d input vector for each action
    """
    observation = np.asarray(sample.observations, dtype=np.float32)

    actions = np.asarray(
        [
            mask_to_vector(int(mask)) for mask in sample.actions_masks
        ],
        dtype=np.float32
    )

    repeated_observation = np.repeat(
        observation[np.newaxis, :],
        len(actions),
        axis=0,
    )

    return np.concatenate(
        (repeated_observation, actions),
        axis=1,
    )

if __name__ == "__main__":
    import big2

    game = big2.Game((1 << 52) - 1, 17)

    snapshot = game.snapshot()
    inputs = encode_action_inputs(snapshot)

    assert len(inputs) == len(snapshot[7])
    assert all(len(x) == 261 for x in inputs)

    game.step(0)

    snapshot = game.snapshot()
    inputs = encode_action_inputs(snapshot)

    assert snapshot[7][0] is None
    assert inputs[0][-52:] == [0.0] * 52

    print("All tests passed")
