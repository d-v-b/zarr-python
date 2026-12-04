"""This package's own use of the state machine it exports.

`ChainedIndexingStateMachine` composes indexing steps onto a `LazyArray` and
checks each step against NumPy — see
`zarr_indexing.testing.stateful` for what the invariants assert and why.

Two sources: a NumPy array, which exercises both built-in readers, and a real
zarr array, whose partitioning is discovered from the store rather than
declared. The zarr case runs a smaller budget: it reads through a store, and it
exercises the same code paths.

The state machine checks both result() and explicit partition assembly against
NumPy, including the shape of each partition's values. test_lazy_array also
provides deterministic selection-chain coverage across source flavors.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest
from hypothesis import settings

from zarr_indexing import IndexTransform, LazyArray, ReadContext
from zarr_indexing.reader import basic_reader, numpy_reader
from zarr_indexing.testing import (
    DEFAULT_SETTINGS,
    ChainedIndexingStateMachine,
    ProjectionReader,
    state_machine_test,
    stateful,
)


class NumpyIndexing(ChainedIndexingStateMachine):
    readers = (numpy_reader,)


TestNumpyIndexing = state_machine_test(NumpyIndexing)


class UnhashableReader:
    __hash__ = None

    def read_into(self, source: Any, context: ReadContext, out: Any, /) -> None:
        basic_reader.read_into(source, context, out)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, UnhashableReader)


def test_reader_set_deduplicates_by_identity_without_hashing() -> None:
    first = UnhashableReader()
    second = UnhashableReader()

    readers = stateful._reader_set(LazyArray(np.arange(3)), (first, first, second))

    assert readers[0] is basic_reader
    assert isinstance(readers[1], ProjectionReader)
    assert readers[2] is first
    assert readers[3] is second
    assert len(readers) == 4


def test_reader_set_keeps_a_declared_projection_reader() -> None:
    """The universal pair is added, not duplicated over a subclass's own."""
    declared = ProjectionReader()

    readers = stateful._reader_set(LazyArray(np.arange(3)), (declared,))

    assert readers == (basic_reader, declared)


def test_projection_reader_reads_like_the_basic_reader() -> None:
    """Gathering from the cell matches the transform's read, a rank-0 cell included."""
    data = np.arange(24).reshape(4, 6)
    views = (
        LazyArray(data).with_parts((3, 4))[1:, ::-2],
        LazyArray(data).with_parts((3, 4)).oindex[[3, 0, 0], 1:5],
        LazyArray(data).with_parts((3, 4))[None, 2],
        # Every point of a rank-0 cell repeats its one value.
        LazyArray(np.array(7))[None].oindex[[0, 0, 0]],
    )
    for view in views:
        np.testing.assert_array_equal(
            np.asarray(view.with_reader(ProjectionReader()).result()),
            np.asarray(view.with_reader(basic_reader).result()),
        )


def test_projection_reader_rejects_an_unplanned_read() -> None:
    """Without a projection there is no cell to gather from."""
    out = np.empty(3, dtype=np.int64)
    with pytest.raises(ValueError, match="has none"):
        ProjectionReader().read_into(
            np.arange(3), ReadContext(IndexTransform.from_shape((3,))), out
        )


class OneDimensionalIndexing(ChainedIndexingStateMachine):
    """The same chains over a rank-1 source.

    The sorted one-dimensional fancy path in `chunk_resolution` is entered only
    when both the input and output ranks are 1, and the output rank is the
    *source's* — so the rank-3 default walls that path off from the machine
    entirely, and from every downstream project told to subclass it. That path
    is where reordering and duplicate coordinates are partitioned, which is the
    corruption class this whole harness exists to catch.
    """

    data = np.arange(30, dtype=np.int64)
    partitionings: ClassVar[tuple[Any, ...]] = (None, (4,), (30,), ((7, 8, 15),))


TestOneDimensionalIndexing = state_machine_test(OneDimensionalIndexing)


class SingletonAxisIndexing(ChainedIndexingStateMachine):
    """A source with an extent-1 axis, which the code must not read as a broadcast one.

    An index array's axis is a singleton either because the map broadcasts over
    it or because the domain is genuinely one cell wide there, and the two are
    told apart by the domain rather than the array. Nothing generated the second
    kind.
    """

    data = np.arange(2 * 1 * 3, dtype=np.int64).reshape(2, 1, 3)
    partitionings: ClassVar[tuple[Any, ...]] = (None, (1, 1, 1), (2, 1, 2))


TestSingletonAxisIndexing = state_machine_test(SingletonAxisIndexing)


class ZarrIndexing(ChainedIndexingStateMachine):
    """The same chains against a zarr array through the universal basic reader."""

    def make_source(self, data: Any) -> Any:
        zarr = pytest.importorskip("zarr")
        array = zarr.create_array({}, shape=data.shape, chunks=(3, 2, 3), dtype=data.dtype)
        array[:] = data
        return array


TestZarrIndexing = state_machine_test(
    ZarrIndexing, config=settings(DEFAULT_SETTINGS, max_examples=50)
)
