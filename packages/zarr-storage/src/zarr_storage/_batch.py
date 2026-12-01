"""Running one operation over many requests, for `Store`'s fallbacks and backends' batch methods.

Both runners yield `(index, result)` pairs as operations finish, so callers map results back to
their requests. A runner keeps at most `window` operations in flight. After the first failure it
starts no new operations (on a pool, it cancels those still queued), lets the running ones finish
(yielding those that succeed), then raises an `ExceptionGroup` of every failure. `Store` turns that
group into a `BatchError`.

`run_many` holds a slot of its `limiter` for each operation. It takes the slot on the calling
thread before the operation goes to the pool, and the pool thread gives it back when the operation
finishes, so pool threads never wait for slots: a narrowly limited batch can't park the threads
every other user of the pool needs.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import FIRST_COMPLETED, wait
from typing import TYPE_CHECKING, Any, TypeVar, TypeVarTuple, Unpack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine, Iterator, Sequence
    from concurrent.futures import Future

    from zarr_storage._resources import Limiter, Slot, ThreadPool

__all__ = ["run_many", "run_many_async"]

R = TypeVar("R")
Ts = TypeVarTuple("Ts")

_MESSAGE = "Operations of a batch failed."


def run_many(
    fn: Callable[[Unpack[Ts]], R],
    requests: Sequence[tuple[*Ts]],
    pool: ThreadPool | None = None,
    window: int = 1,
    limiter: Limiter | None = None,
) -> Iterator[tuple[int, R]]:
    """Call `fn(*request)` for each request: one at a time, or on `pool`, `window` at once, each
    holding a slot of `limiter` if one is given.

    Called from one of `pool`'s own threads, it runs one at a time on that thread: waiting there
    for work queued behind it on the same pool could wait forever.
    """
    if pool is None or pool.in_worker():
        return _run_serially(fn, requests, limiter)
    return _run_on(pool, fn, requests, window, limiter)


def _take(limiter: Limiter | None) -> Slot | None:
    """A slot of `limiter`, entered on the calling thread; `None` without a limiter."""
    if limiter is None:
        return None
    slot = limiter.slot()
    slot.__enter__()
    return slot


def _give_back(slot: Slot | None) -> None:
    if slot is not None:
        slot.__exit__(None, None, None)


def _holding(slot: Slot | None, fn: Callable[[Unpack[Ts]], R], *args: *Ts) -> R:
    """`fn(*args)`, then give back `slot`, which the submitting thread took."""
    try:
        return fn(*args)
    finally:
        _give_back(slot)


def _run_serially(
    fn: Callable[[Unpack[Ts]], R], requests: Sequence[tuple[*Ts]], limiter: Limiter | None
) -> Iterator[tuple[int, R]]:
    for index, request in enumerate(requests):
        try:
            result = _holding(_take(limiter), fn, *request)
        except Exception as error:  # noqa: BLE001 -- every failure is reported, in the group
            raise ExceptionGroup(_MESSAGE, [error]) from None
        yield index, result


def _run_on(
    pool: ThreadPool,
    fn: Callable[[Unpack[Ts]], R],
    requests: Sequence[tuple[*Ts]],
    window: int,
    limiter: Limiter | None,
) -> Iterator[tuple[int, R]]:
    pending: dict[Future[R], tuple[int, Slot | None]] = {}
    errors: list[Exception] = []
    started = 0
    try:
        while pending or (not errors and started < len(requests)):
            while not errors and started < len(requests) and len(pending) < window:
                slot = _take(limiter)
                try:
                    future = pool.submit(_holding, slot, fn, *requests[started])
                except BaseException:
                    _give_back(slot)
                    raise
                pending[future] = (started, slot)
                started += 1
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                index, _slot = pending.pop(future)
                error = future.exception()
                if error is None:
                    yield index, future.result()
                elif isinstance(error, Exception):
                    errors.append(error)
                else:
                    raise error
            if errors:
                _cancel_queued(pending)
    finally:
        _cancel_queued(pending)
    if errors:
        raise ExceptionGroup(_MESSAGE, errors)


def _cancel_queued(pending: dict[Future[R], tuple[int, Slot | None]]) -> None:
    """Cancel the operations in `pending` that haven't started, giving back their slots; those
    running stay, and give back their own."""
    for future, (_index, slot) in list(pending.items()):
        if future.cancel():
            del pending[future]
            _give_back(slot)


async def run_many_async(
    fn: Callable[[Unpack[Ts]], Coroutine[Any, Any, R]],
    requests: Sequence[tuple[*Ts]],
    window: int = 1,
) -> AsyncIterator[tuple[int, R]]:
    """Await `fn(*request)` for each request, `window` at once."""
    pending: dict[asyncio.Task[R], int] = {}
    errors: list[Exception] = []
    started = 0
    try:
        while pending or (not errors and started < len(requests)):
            while not errors and started < len(requests) and len(pending) < window:
                pending[asyncio.ensure_future(fn(*requests[started]))] = started
                started += 1
            done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                index = pending.pop(task)
                error = task.exception()
                if error is None:
                    yield index, task.result()
                elif isinstance(error, Exception):
                    errors.append(error)
                else:
                    raise error
    finally:
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    if errors:
        raise ExceptionGroup(_MESSAGE, errors)
