"""Canonical error types raised by the transform algebra.

The two index errors subclass the built-in `IndexError`, so an
`except IndexError` catch site keeps working unchanged whichever library
raised. `zarr.errors` defines classes of the same names, and they are *not*
these objects: `zarr.errors.BoundsCheckError is BoundsCheckError` is false.
Catching zarr's class does not catch this package's errors. Import these from
here, or catch their shared built-in `IndexError` base to handle both
libraries.

`NoBasicSelectionError`, the refusal to lower a transform to a basic
selection, subclasses `ValueError` and has no `zarr.errors` counterpart.
"""

from __future__ import annotations

__all__ = [
    "BoundsCheckError",
    "NoBasicSelectionError",
    "VindexInvalidSelectionError",
]


class NoBasicSelectionError(ValueError):
    """The transform has no basic-selection spelling.

    `IndexTransform.as_basic_selection` is a conservative partial function.
    It lowers the reads that take one source axis per result axis, in
    increasing order, each an arithmetic progression of nonnegative
    coordinates, and refuses everything else with this error rather than
    approximating: a query's lookup table, a stride-0 broadcast, transposed
    or repeated axes, a negative coordinate. It also refuses a few
    degenerate transforms NumPy could spell, such as a transposed or
    broadcast axis of extent 0 or 1. A refusal never means the read is
    impossible, only that it needs `IndexTransform.decompose` or a reader.
    `IndexTransform.decompose` refuses only the negative coordinate.

    A dedicated subclass, so a consumer's fallback
    (`except NoBasicSelectionError: read through a reader instead`) cannot
    silently absorb a defect that raises a plain `ValueError`.

    Examples
    --------
    >>> from zarr_indexing import IndexTransform
    >>> IndexTransform.from_shape((10,)).oindex[[3, 1, 1]].as_basic_selection()
    Traceback (most recent call last):
        ...
    zarr_indexing.errors.NoBasicSelectionError: ...
    """


class VindexInvalidSelectionError(IndexError):
    """A wrapper `vindex` selection contained a slice.

    Raised by `LazyArray`'s selection validation: the wrapper's vectorized
    dialect accepts coordinate selections (integer arrays, with scalars and
    an ellipsis) or a single boolean mask, and rejects slices with this
    error. Other invalid entries raise plain `IndexError`, and the
    engine-level `IndexTransform.vindex` is wider — it accepts residual
    slice dimensions without raising.

    Examples
    --------
    Raised by the wrapper, not the engine — a slice inside `vindex`:

    >>> import numpy as np
    >>> from zarr_indexing import LazyArray
    >>> view = LazyArray.from_numpy(np.arange(12).reshape(3, 4))
    >>> view.vindex[np.array([0, 2]), :]
    Traceback (most recent call last):
        ...
    zarr_indexing.errors.VindexInvalidSelectionError: ...
    """


class BoundsCheckError(IndexError):
    """A selection addressed coordinates outside the domain being indexed.

    Raised for out-of-domain integer indices, slice bounds, index-array
    values, and points passed to `IndexTransform.apply`. Coordinates in this
    algebra are literal: they are never clamped, and a negative value below
    the domain's `inclusive_min` is out of bounds rather than counted from
    the end.

    Examples
    --------
    >>> from zarr_indexing import IndexTransform
    >>> IndexTransform.from_shape((8,)).apply((9,))
    Traceback (most recent call last):
        ...
    zarr_indexing.errors.BoundsCheckError: ...

    A negative index is a literal coordinate, not "from the end":

    >>> IndexTransform.from_shape((8,))[-1]
    Traceback (most recent call last):
        ...
    zarr_indexing.errors.BoundsCheckError: ...
    """
