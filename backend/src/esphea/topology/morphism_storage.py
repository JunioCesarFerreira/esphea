"""Columnar storage of morphism analysis results (Apache Parquet).

An analysis directory holds ``meta.json`` and:

* ``bars.parquet`` - ``epsilon_index, module, dimension, birth, death``: the barcodes of
  the union zigzag, of ``im phi`` and of the zigzag of every candidate (``module``:
  ``union``, ``image``, ``rips``), in steps of the zigzag ``P_0 -> R_1 <- P_1 ...``;
* ``diamond.parquet`` - ``epsilon_index, dimension, birth, death``: the bars of the zigzag
  ``Z`` they are computed from, in its own steps (``P_t`` at ``4t``);
* ``pointwise.parquet`` - ``epsilon_index, dimension, generation`` and the fields of
  ``POINTWISE_FIELDS`` (Betti numbers of ``P_t``, ``W_t`` and ``C_t``, and the rank,
  kernel and cokernel of ``phi_t``).

``meta.json`` records the scales and, per scale, the simplices of the two zigzags.
Written to a temporary directory and renamed atomically.
"""

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from esphea.core.types import IntArray
from esphea.topology.morphism import POINTWISE_FIELDS, ModuleBars, MorphismModule, MorphismResult

SCHEMA_VERSION = 1
_META = "meta.json"
_BARS = "bars.parquet"
_DIAMOND = "diamond.parquet"
_POINTWISE = "pointwise.parquet"


class MorphismResultWriter:
    def __init__(self, directory: Path, *, epsilons: tuple[float, ...], max_dimension: int) -> None:
        self._directory = directory
        self._epsilons = epsilons
        self._max_dimension = max_dimension
        self._n_generations: int | None = None
        self._bars: list[pa.Table] = []
        self._diamond: list[pa.Table] = []
        self._pointwise: list[pa.Table] = []
        self._scales: list[dict[str, Any]] = []

    @staticmethod
    def _table(epsilon_index: int, bars: ModuleBars, module: MorphismModule | None) -> pa.Table:
        n = len(bars.birth)
        columns: dict[str, Any] = {"epsilon_index": pa.array(np.full(n, epsilon_index), pa.int8())}
        if module is not None:
            columns["module"] = pa.array([module.value] * n, pa.string())
        columns["dimension"] = pa.array(bars.dimension, pa.int8())
        columns["birth"] = pa.array(bars.birth, pa.int32())
        columns["death"] = pa.array(bars.death, pa.int32())
        return pa.table(columns)

    def add_result(self, epsilon_index: int, result: MorphismResult) -> None:
        self._n_generations = result.n_generations
        self._scales.append({"epsilon": result.epsilon, "n_simplices": result.n_simplices})
        for module in MorphismModule:
            self._bars.append(self._table(epsilon_index, result.bars[module], module))
        assert result.diamond is not None
        self._diamond.append(self._table(epsilon_index, result.diamond, None))
        dims, gens = np.meshgrid(
            np.arange(result.max_dimension + 1), np.arange(result.n_generations + 1), indexing="ij"
        )
        columns: dict[str, Any] = {
            "epsilon_index": pa.array(np.full(dims.size, epsilon_index), pa.int8()),
            "dimension": pa.array(dims.ravel(), pa.int8()),
            "generation": pa.array(gens.ravel(), pa.int32()),
        }
        for name in POINTWISE_FIELDS:
            columns[name] = pa.array(result.pointwise[name].ravel(), pa.int32())
        self._pointwise.append(pa.table(columns))

    def close(self) -> None:
        if self._n_generations is None:
            raise RuntimeError("add_result must be called before close")
        temporary = self._directory.with_name(self._directory.name + ".tmp")
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True)
        for name, tables in ((_BARS, self._bars), (_DIAMOND, self._diamond)):
            pq.write_table(pa.concat_tables(tables), temporary / name, compression="zstd")
        pq.write_table(
            pa.concat_tables(self._pointwise), temporary / _POINTWISE, compression="zstd"
        )
        meta = {
            "schema_version": SCHEMA_VERSION,
            "epsilons": list(self._epsilons),
            "max_dimension": self._max_dimension,
            "n_generations": self._n_generations,
            "scales": self._scales,
        }
        (temporary / _META).write_text(json.dumps(meta))
        shutil.rmtree(self._directory, ignore_errors=True)
        temporary.rename(self._directory)


class MorphismResultReader:
    def __init__(self, directory: Path) -> None:
        meta_path = directory / _META
        if not meta_path.exists():
            raise FileNotFoundError(f"no morphism results in {directory}")
        meta = json.loads(meta_path.read_text())
        self._directory = directory
        self.epsilons: list[float] = meta["epsilons"]
        self.max_dimension: int = meta["max_dimension"]
        self.n_generations: int = meta["n_generations"]
        self.n_steps = 2 * self.n_generations + 1
        self.scales: list[dict[str, Any]] = meta.get("scales", [])

    def _check(self, epsilon_index: int, dimension: int) -> None:
        if not 0 <= epsilon_index < len(self.epsilons):
            raise KeyError(f"epsilon index {epsilon_index} does not exist")
        if not 0 <= dimension <= self.max_dimension:
            raise KeyError(f"H{dimension} was not computed")

    def bars(self, epsilon_index: int, module: MorphismModule, dimension: int) -> IntArray:
        """Bars of ``module`` as rows ``(birth, death)``, in steps of the original zigzag."""
        self._check(epsilon_index, dimension)
        table = pq.read_table(
            self._directory / _BARS,
            columns=["birth", "death"],
            filters=[
                ("epsilon_index", "=", epsilon_index),
                ("module", "=", module.value),
                ("dimension", "=", dimension),
            ],
        )
        return np.column_stack(
            [table.column("birth").to_numpy(), table.column("death").to_numpy()]
        ).astype(np.intp)

    def diamond_bars(self, epsilon_index: int, dimension: int) -> IntArray:
        """Bars of the zigzag ``Z`` as rows ``(birth, death)``, in its own steps."""
        self._check(epsilon_index, dimension)
        table = pq.read_table(
            self._directory / _DIAMOND,
            columns=["birth", "death"],
            filters=[("epsilon_index", "=", epsilon_index), ("dimension", "=", dimension)],
        )
        return np.column_stack(
            [table.column("birth").to_numpy(), table.column("death").to_numpy()]
        ).astype(np.intp)

    def pointwise(self, epsilon_index: int, dimension: int) -> dict[str, IntArray]:
        """``POINTWISE_FIELDS`` per generation ``0 .. T``."""
        self._check(epsilon_index, dimension)
        table = pq.read_table(
            self._directory / _POINTWISE,
            filters=[("epsilon_index", "=", epsilon_index), ("dimension", "=", dimension)],
        ).sort_by("generation")
        return {name: table.column(name).to_numpy().astype(np.intp) for name in POINTWISE_FIELDS}
