from dataclasses import dataclass
import numpy as np
import random
from typing import Generic, TypeVar

T = TypeVar("T")

@dataclass(slots=True)
class TrainingSample:
    observations: np.ndarray # (209,), float32
    actions_masks: np.ndarray # (n_actions,), uint64
    targets: np.ndarray # (n_actions,), float32
    iteration: int

    @property
    def nbytes(self) -> int:
        return (
            self.observations.nbytes +
            self.actions_masks.nbytes +
            self.targets.nbytes
        )

class ReservoirBuffer(Generic[T]):
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Capacity must be a positive integer")

        self.capacity = capacity
        self.seen = 0
        self.buffer: list[T] = []
        self.payload_bytes = 0

    def __len__(self) -> int:
        return len(self.buffer)

    @staticmethod
    def _sample_nbytes(sample) -> int:
        return int(getattr(sample, "nbytes", 0))

    def add(self, sample: T):
        self.seen += 1

        if len(self.buffer) < self.capacity:
            self.buffer.append(sample)
            self.payload_bytes += self._sample_nbytes(sample)
        else:
            j = random.randrange(self.seen)
            if j < self.capacity:
                old_sample = self.buffer[j]
                self.payload_bytes -= self._sample_nbytes(old_sample)

                self.buffer[j] = sample
                self.payload_bytes += self._sample_nbytes(sample)

    def sample(self, batch_size: int) -> list[T]:
        if batch_size <= 0:
            raise ValueError("Batch size must be a positive integer")
        if batch_size > len(self.buffer):
            raise ValueError("Batch size cannot exceed the number of samples in the buffer")

        return random.sample(self.buffer, batch_size)

if __name__ == "__main__":
    samples = [1, 2, 3, 4, 5]
    buffer = ReservoirBuffer[TrainingSample](10)
    for sample in samples:
        buffer.add(sample)
    assert buffer.buffer == samples
    assert buffer.seen == 5

    buffer = ReservoirBuffer[TrainingSample](3)
    for i in range(1000):
        buffer.add(i)
    assert buffer.seen == 1000
    assert len(buffer.buffer) == 3

    assert len(buffer.sample(2)) == 2

    print("All tests passed")
