"""Batch samplers. Each yields arrays of row indices.

PerMSABatchSampler (model2) reproduces the original custom BatchGenerator:
  * an MSA group contributes only if it has more rows than batch_size;
  * its rows are shuffled and cut into full batches, so every batch comes
    from a single MSA;
  * leftover rows (plus a `mixed_portion` of each MSA's full batches) go into a
    mixed pool, which is used only when only_intra_msa=False;
  * per_aligner=True splits each MSA further by aligner (the "true" MSA excluded);
  * repeats>1 cuts each MSA several times per epoch.
Training samplers rebuild their batches every epoch. Validation samplers
(fixed=True) build them once.

RandomBatchSampler (model1) shuffles rows across MSA groups; with
per_aligner=True every batch holds a single aligner's rows.

PopulationBatchSampler draws random sub-populations of one MSA group's candidates
(an evolutionary-search "generation"); see the class docstring.
"""
from __future__ import annotations

import math
from typing import Iterator, Optional

import numpy as np


class PerMSABatchSampler:
    def __init__(
        self,
        groups: np.ndarray,
        batch_size: int,
        aligners: Optional[np.ndarray] = None,
        repeats: int = 1,
        mixed_portion: float = 0.0,
        per_aligner: bool = False,
        only_intra_msa: bool = True,
        fixed: bool = False,
        seed: Optional[int] = None,
    ):
        self.batch_size = int(batch_size)
        self.repeats = int(repeats)
        self.mixed_portion = float(mixed_portion)
        self.per_aligner = per_aligner
        self.only_intra_msa = only_intra_msa
        self.fixed = fixed
        self.rng = np.random.default_rng(seed)

        groups = np.asarray(groups)
        self._group_rows = _indices_by_key(groups)
        if per_aligner:
            if aligners is None:
                raise ValueError("per_aligner=True requires aligners")
            aligners = np.asarray(aligners)
            self._group_rows = [
                rows[aligners[rows] == a]
                for rows in self._group_rows
                for a in np.unique(aligners[rows]) if a != "true"
            ]
        self._batches = self._build()
        if not self._batches:
            raise ValueError(
                f"No batches could be built: every MSA group has <= batch_size ({self.batch_size}) rows. "
                "Lower train.batch_size.")

    def _split(self, idx: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        n_full = len(idx) // self.batch_size
        n_out = math.floor(self.mixed_portion * n_full)
        n_keep = n_full - n_out
        batches = [idx[i * self.batch_size:(i + 1) * self.batch_size] for i in range(n_keep)]
        return batches, idx[n_keep * self.batch_size:]

    def _build(self) -> list[np.ndarray]:
        intra: list[np.ndarray] = []
        leftovers: list[np.ndarray] = []
        for rows in self._group_rows:
            if len(rows) <= self.batch_size:
                continue
            for _ in range(self.repeats):
                batches, rest = self._split(self.rng.permutation(rows))
                intra.extend(batches)
                leftovers.append(rest)

        batches = intra
        if not self.only_intra_msa and leftovers:
            pool = self.rng.permutation(np.concatenate(leftovers))
            n_full = len(pool) // self.batch_size
            batches = intra + [pool[i * self.batch_size:(i + 1) * self.batch_size] for i in range(n_full)]
        return batches

    def __iter__(self) -> Iterator[np.ndarray]:
        if not self.fixed:
            self._batches = self._build()
        for i in self.rng.permutation(len(self._batches)):
            yield self._batches[i]

    def __len__(self) -> int:
        return len(self._batches)


class RandomBatchSampler:
    """Shuffled mini-batches mixing all MSA groups (model1).

    per_aligner=True: each batch holds rows of a single aligner (drawn from any
    MSA group); rows of the "true" MSA are left out, as in PerMSABatchSampler.
    The last batch of each pool may be smaller than batch_size.
    """

    def __init__(self, n_rows: int, batch_size: int, shuffle: bool = True, seed: Optional[int] = None,
                 aligners: Optional[np.ndarray] = None, per_aligner: bool = False):
        self.n_rows = int(n_rows)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        if per_aligner:
            if aligners is None:
                raise ValueError("per_aligner=True requires aligners")
            aligners = np.asarray(aligners)
            self._pools = [np.flatnonzero(aligners == a) for a in np.unique(aligners) if a != "true"]
        else:
            self._pools = [np.arange(self.n_rows)]

    def _batches(self) -> list[np.ndarray]:
        batches = []
        for pool in self._pools:
            order = self.rng.permutation(pool) if self.shuffle else pool
            batches.extend(order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size))
        return batches

    def __iter__(self) -> Iterator[np.ndarray]:
        batches = self._batches()
        order = self.rng.permutation(len(batches)) if self.shuffle and len(self._pools) > 1 else range(len(batches))
        for i in order:
            yield batches[i]

    def __len__(self) -> int:
        return sum(math.ceil(len(p) / self.batch_size) for p in self._pools)


class PopulationBatchSampler:
    """Each batch is a random sub-population of one MSA group's candidates.

    Per epoch, every group (every group x aligner with per_aligner=True) yields `repeats`
    sub-populations; each has a size drawn uniformly from [min_size, max_size] (capped at the
    group size; max_size=0 means the whole group) and is sampled without replacement. Rows of
    the true/reference MSA (aligner "true") are never included: they are not real candidates.
    The trainer re-scales features and labels within each sub-population (population_rescale),
    so the model sees populations as it will at inference.
    fixed=True builds the batches once (validation).
    """

    def __init__(self, groups: np.ndarray, min_size: int = 20, max_size: int = 0, repeats: int = 4,
                 aligners: Optional[np.ndarray] = None, per_aligner: bool = False,
                 fixed: bool = False, seed: Optional[int] = None):
        self.min_size = max(2, int(min_size))
        self.max_size = int(max_size)
        self.repeats = max(1, int(repeats))
        self.fixed = fixed
        self.rng = np.random.default_rng(seed)
        groups = np.asarray(groups)
        units = _indices_by_key(groups)
        if aligners is not None:
            aligners = np.asarray(aligners)
            units = [rows[aligners[rows] != "true"] for rows in units]
            if per_aligner:
                units = [rows[aligners[rows] == a] for rows in units for a in np.unique(aligners[rows])]
        elif per_aligner:
            raise ValueError("per_aligner=True requires aligners")
        self._units = [rows for rows in units if len(rows) >= 2]
        if not self._units:
            raise ValueError("No MSA group has at least 2 candidate rows for population batches.")
        self._batches = self._build()

    def _size(self, n: int) -> int:
        hi = n if self.max_size <= 0 else min(self.max_size, n)
        lo = min(self.min_size, hi)
        return int(self.rng.integers(lo, hi + 1))

    def _build(self) -> list[np.ndarray]:
        return [np.sort(self.rng.choice(rows, self._size(len(rows)), replace=False))
                for rows in self._units for _ in range(self.repeats)]

    def __iter__(self) -> Iterator[np.ndarray]:
        if not self.fixed:
            self._batches = self._build()
        for i in self.rng.permutation(len(self._batches)):
            yield self._batches[i]

    def __len__(self) -> int:
        return len(self._units) * self.repeats


def group_chunks(groups: np.ndarray, batch_size: int) -> list[np.ndarray]:
    """Deterministic per-MSA chunks that cover every row (for evaluating a loss on a test set)."""
    chunks = []
    for rows in _indices_by_key(np.asarray(groups)):
        chunks.extend(rows[i:i + batch_size] for i in range(0, len(rows), batch_size))
    return chunks


def _indices_by_key(keys: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(keys, kind="stable")
    _, starts = np.unique(keys[order], return_index=True)
    return np.split(order, starts[1:])
