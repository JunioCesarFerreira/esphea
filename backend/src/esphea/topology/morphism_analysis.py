"""Morphism analysis of a run at several fixed scales."""

from collections.abc import Callable

from esphea.experiments.storage import SnapshotReader
from esphea.topology.clouds import Normalizer
from esphea.topology.config import MorphismAnalysisConfig
from esphea.topology.morphism import compute_morphism
from esphea.topology.morphism_storage import MorphismResultWriter
from esphea.topology.zigzag import DEFAULT_MAX_BYTES, ZigzagSequence


class MorphismAnalyzer:
    def __init__(
        self,
        config: MorphismAnalysisConfig,
        *,
        normalizer: Normalizer,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        self._config = config
        self._normalizer = normalizer
        self._max_bytes = max_bytes

    def analyze(
        self,
        reader: SnapshotReader,
        writer: MorphismResultWriter,
        *,
        progress: Callable[[int, int], None] = lambda done, total: None,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> None:
        sequence = ZigzagSequence.from_snapshots(reader, self._normalizer)
        total = 2 * len(self._config.epsilons)  # two zigzags per scale
        done = 0
        progress(done, total)

        def advance() -> None:
            nonlocal done
            done += 1
            progress(done, total)

        for index, epsilon in enumerate(self._config.epsilons):
            result = compute_morphism(
                sequence,
                epsilon,
                self._config.max_dimension,
                max_bytes=self._max_bytes,
                should_stop=should_stop,
                on_zigzag=advance,
            )
            writer.add_result(index, result)
        writer.close()
