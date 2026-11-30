"""The interface for reading and writing an array as a value: `ArrayIO` (synchronous)
and `AsyncArrayIO` (asynchronous).

An implementation holds an array's metadata, bound to a location in a store. It is a
value: metadata changes (`with_shape`, `with_attrs`) return a new value and store
nothing, `store_metadata` stores a value's metadata, and every operation acts on the
value's metadata as it is, whatever the store holds now. How a value is made (opening
an array, binding metadata) is up to each implementation and is not part of the
interface.

zarr-python implements it with `zarr.core.array.ZarrArrayIO` and
`zarr.core.array.AsyncZarrArrayIO`. The interface is kept to what another
implementation, such as one built on zarrs, can provide without zarr-python's
internals:

- A selection is an array subset: slices with a step of 1 and `Ellipsis`, and the
  data read or written has the subset's shape. Slice bounds mean what they mean to
  NumPy: a negative bound counts from the end, a bound past the end is clipped, and a
  slice that ends before it starts is empty. A tuple with fewer entries than
  dimensions selects all of the trailing ones. The type of the error an
  implementation raises for a selection it refuses is not part of the interface.
  Integers are not selections, because implementations differ on whether an integer
  keeps its axis; select one element of an axis with `slice(i, i + 1)`. NumPy
  indexing (integers that drop axes, steps, index arrays) belongs to a layer above,
  such as `zarr.Array`.
- Data read comes back as an array that `numpy.asarray` accepts (`ArrayResult`),
  which may also export through DLPack, for `numpy.from_dlpack` or another library's
  `from_dlpack`. Data written is an array that exports through DLPack (`ArrayData`),
  with exactly the selected region's shape and the array's data type: nothing is
  broadcast or cast, so that the same data means the same values to every
  implementation. Byte order is not part of the data type; DLPack carries native
  byte order, which every implementation reads. An implementation may refuse data it
  cannot import: on a device it cannot read, of a data type or byte order it does not
  take (DLPack has no strings, for example), or not in C order. Refusals differ
  between implementations; values written do not.
- Chunk indices are non-negative integers, one for each dimension. Reading or
  writing a chunk outside the chunk grid is not part of the interface. A chunk is
  read and written in its full shape, as zarrs reads and writes it: a chunk at the
  array's edge includes the part past the array's shape. That part's values are not
  part of the interface: what it reads as for a stored chunk, and whether data
  written there counts when deciding if a chunk holds only the fill value and is not
  stored (a missing chunk reads as the fill value there as everywhere).
- Runtime choices are per operation: `read_missing_chunks` on reads,
  `store_empty_chunks` on writes. Implementations may take more keyword options.
"""

from __future__ import annotations

from types import EllipsisType
from typing import TYPE_CHECKING, Any, Protocol, Self, runtime_checkable

from typing_extensions import CapsuleType

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence


__all__ = [
    "ArrayData",
    "ArrayIO",
    "ArrayResult",
    "AsyncArrayIO",
    "Selection",
    "SupportsDLPack",
]

type Selection = slice | EllipsisType | tuple[slice | EllipsisType, ...]
"""An array subset: slices with a step of 1 and at most one `Ellipsis`."""


@runtime_checkable
class SupportsDLPack(Protocol):
    """An array that exports its data through DLPack, as NumPy, CuPy, PyTorch and JAX
    arrays do."""

    def __dlpack__(
        self,
        *,
        stream: int | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> CapsuleType:
        """Export the data as a DLPack capsule, with the keywords of the Python array
        API standard."""
        ...

    def __dlpack_device__(self) -> tuple[int, int]: ...


@runtime_checkable
class ArrayResult(Protocol):
    """Data read from an array: an array that `numpy.asarray` accepts, through
    `__array__`. A NumPy array is one. A result may also export through DLPack
    (`SupportsDLPack`), for `numpy.from_dlpack` and other libraries' `from_dlpack`, but
    not every result can: DLPack has no strings or other variable-length data, and
    NumPy exports only native byte order."""

    def __array__(self, dtype: Any = ..., /, *, copy: bool | None = ...) -> Any: ...


type ArrayData = SupportsDLPack
"""Data to write to an array: an array that exports through DLPack, such as a NumPy,
CuPy, PyTorch or JAX array, with exactly the selected region's shape and the array's
data type. An implementation may refuse data on a device it cannot read, or of a data
type it cannot import."""


@runtime_checkable
class AsyncArrayIO(Protocol):
    """An array as a value, read and written asynchronously (see the module
    documentation)."""

    @property
    def metadata(self) -> Mapping[str, object]:
        """The array's metadata document, which another value can be made from."""
        ...

    @property
    def attrs(self) -> Mapping[str, object]:
        """The array's user attributes."""
        ...

    @property
    def shape(self) -> Sequence[int]:
        """The shape of the array."""
        ...

    @property
    def needs_repair(self) -> bool:
        """Whether chunks cannot be stored until `store_metadata` has stored this
        value's metadata, because it was repaired from a stored document in a way that
        moves chunks. An implementation that repairs nothing returns `False`."""
        ...

    def with_shape(self, shape: Sequence[int], /) -> Self:
        """This array with `shape`; nothing is stored and no chunk is erased."""
        ...

    def with_attrs(self, attrs: Mapping[str, Any], /) -> Self:
        """This array with the user attributes `attrs`, which replace the old ones;
        nothing is stored."""
        ...

    async def store_metadata(self) -> Self:
        """Store this value's metadata, replacing what is stored, and return the array
        as stored."""
        ...

    async def erase_metadata(self) -> None:
        """Delete the array's metadata from the store; succeeds if there is none."""
        ...

    async def erase_chunk(self, chunk_indices: Sequence[int], /) -> None:
        """Delete the chunk at `chunk_indices`; succeeds if there is none."""
        ...

    async def erase_chunks(self, chunk_indices: Iterable[Sequence[int]], /) -> None:
        """Delete the chunk at each of `chunk_indices`."""
        ...

    async def retrieve_array_subset(
        self, selection: Selection, /, *, read_missing_chunks: bool = True
    ) -> ArrayResult:
        """The values at `selection`. A missing chunk reads as the fill value, or
        raises with `read_missing_chunks=False`."""
        ...

    async def store_array_subset(
        self, selection: Selection, data: ArrayData, /, *, store_empty_chunks: bool = False
    ) -> None:
        """Write `data` at `selection`. A chunk left holding only the fill value is
        deleted, unless `store_empty_chunks`."""
        ...

    async def retrieve_chunk(
        self, chunk_indices: Sequence[int], /, *, read_missing_chunks: bool = True
    ) -> ArrayResult:
        """The values of the chunk at `chunk_indices`, in the chunk's full shape."""
        ...

    async def store_chunk(
        self,
        chunk_indices: Sequence[int],
        data: ArrayData,
        /,
        *,
        store_empty_chunks: bool = False,
    ) -> None:
        """Write `data`, in the chunk's full shape, as the chunk at `chunk_indices`."""
        ...

    async def __getitem__(self, selection: Selection, /) -> ArrayResult:
        """`retrieve_array_subset(selection)`."""
        ...


@runtime_checkable
class ArrayIO(Protocol):
    """An array as a value, read and written synchronously: the same operations as
    `AsyncArrayIO`, returning their results directly (see the module documentation)."""

    @property
    def metadata(self) -> Mapping[str, object]:
        """See `AsyncArrayIO.metadata`."""
        ...

    @property
    def attrs(self) -> Mapping[str, object]:
        """See `AsyncArrayIO.attrs`."""
        ...

    @property
    def shape(self) -> Sequence[int]:
        """See `AsyncArrayIO.shape`."""
        ...

    @property
    def needs_repair(self) -> bool:
        """See `AsyncArrayIO.needs_repair`."""
        ...

    def with_shape(self, shape: Sequence[int], /) -> Self:
        """See `AsyncArrayIO.with_shape`."""
        ...

    def with_attrs(self, attrs: Mapping[str, Any], /) -> Self:
        """See `AsyncArrayIO.with_attrs`."""
        ...

    def store_metadata(self) -> Self:
        """See `AsyncArrayIO.store_metadata`."""
        ...

    def erase_metadata(self) -> None:
        """See `AsyncArrayIO.erase_metadata`."""
        ...

    def erase_chunk(self, chunk_indices: Sequence[int], /) -> None:
        """See `AsyncArrayIO.erase_chunk`."""
        ...

    def erase_chunks(self, chunk_indices: Iterable[Sequence[int]], /) -> None:
        """See `AsyncArrayIO.erase_chunks`."""
        ...

    def retrieve_array_subset(
        self, selection: Selection, /, *, read_missing_chunks: bool = True
    ) -> ArrayResult:
        """See `AsyncArrayIO.retrieve_array_subset`."""
        ...

    def store_array_subset(
        self, selection: Selection, data: ArrayData, /, *, store_empty_chunks: bool = False
    ) -> None:
        """See `AsyncArrayIO.store_array_subset`."""
        ...

    def retrieve_chunk(
        self, chunk_indices: Sequence[int], /, *, read_missing_chunks: bool = True
    ) -> ArrayResult:
        """See `AsyncArrayIO.retrieve_chunk`."""
        ...

    def store_chunk(
        self,
        chunk_indices: Sequence[int],
        data: ArrayData,
        /,
        *,
        store_empty_chunks: bool = False,
    ) -> None:
        """See `AsyncArrayIO.store_chunk`."""
        ...

    def __getitem__(self, selection: Selection, /) -> ArrayResult:
        """See `AsyncArrayIO.retrieve_array_subset`."""
        ...

    def __setitem__(self, selection: Selection, data: ArrayData, /) -> None:
        """See `AsyncArrayIO.store_array_subset`."""
        ...
