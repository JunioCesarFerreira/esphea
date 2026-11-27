from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

MAX_DIMENSION: int
MAX_STEPS: int

class MemoryBudgetExceededError(MemoryError): ...

def rips_zigzag(
    points: NDArray[np.float64],
    first: NDArray[np.int32],
    last: NDArray[np.int32],
    n_steps: int,
    epsilon: float,
    max_dim: int,
    max_bytes: int,
    track: list[int],
    events: bool,
    callback: Callable[[int, int], bool | None] | None,
    shortcuts: bool = True,
    rebuild_ratio: int = 4,
) -> dict[str, Any]: ...
def filtration_zigzag(
    vertices: NDArray[np.uint32],
    sizes: NDArray[np.uint8],
    first: NDArray[np.int32],
    last: NDArray[np.int32],
    n_steps: int,
    max_dim: int,
    max_bytes: int,
    track: list[int],
    events: bool,
    callback: Callable[[int, int], bool | None] | None,
    rebuild_ratio: int = 4,
) -> dict[str, Any]: ...
