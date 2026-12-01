"""A backend over a directory on the local filesystem."""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import stat
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Self, TypedDict, TypeVar

from zarr_storage._buffers import byte_view
from zarr_storage._byte_range import resolve
from zarr_storage._errors import (
    InvalidKeyError,
    KeyConflictError,
    UnsupportedOperationError,
)
from zarr_storage._keys import check_key
from zarr_storage._types import (
    Copied,
    Deleted,
    Found,
    FoundRanges,
    Generation,
    Key,
    Missing,
    ObjectMetadata,
    Prefix,
    Unchanged,
    Written,
)
from zarr_storage.backends._common import IfMatch, always, if_absent

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Sequence
    from io import BufferedReader

    from typing_extensions import Buffer

    from zarr_storage._types import ByteRange, ListItem, Rejected

__all__ = ["RESERVED_SUFFIX", "LocalBackend", "segment_problem"]

RESERVED_SUFFIX = ".__zarr_local"
"""File names ending with this suffix belong to the backend: temporary files and lock files.

Keys with a segment ending in it are refused, and listings skip such names, as TensorStore's file
driver does for its own lock files.
"""

_LOCK_NAME = f"lock{RESERVED_SUFFIX}"
_STAGING_NAME = f"staging{RESERVED_SUFFIX}"
"""The directory under the root where writes stage values before renaming them into place."""

_WRITE_ATTEMPTS = 64
"""How many times a write starts over after a concurrent `delete_dir` removed its directory."""

_WINDOWS = sys.platform == "win32"

_WINDOWS_DEVICE_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL"]
    + [f"{name}{i}" for name in ("COM", "LPT") for i in [*range(1, 10), "¹", "²", "³"]]
)
_WINDOWS_FORBIDDEN_CHARACTERS = frozenset('<>:"\\|?*') | frozenset(chr(i) for i in range(32))

_FD_WALK = (
    os.open in os.supports_dir_fd
    and os.unlink in os.supports_dir_fd
    and os.rmdir in os.supports_dir_fd
    and os.scandir in os.supports_fd
    and hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_DIRECTORY")
)
"""Whether `delete_dir` can walk by file descriptor, so a directory swapped for a symlink while it
walks is never followed (as `shutil.rmtree` does where it can). Not on Windows."""

_DIRECTORY_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
"""Open a directory itself, refusing a symlink in its place."""

_NOT_A_DIRECTORY_HERE = (errno.ENOTDIR, errno.ELOOP)
"""What opening a name with `_DIRECTORY_FLAGS` reports when the name is a file or a symlink."""

_IO_REPARSE_TAG_MOUNT_POINT = 0xA0000003
"""The reparse tag of a Windows directory junction, which `is_symlink` doesn't report."""

R = TypeVar("R")
T = TypeVar("T")


class _State(TypedDict):
    root: str
    device: int
    closed: bool


class _Retry(Exception):
    """A concurrent `delete_dir` removed a directory a write was using; start the write over."""


_NONBLOCK = getattr(os, "O_NONBLOCK", 0)

_TRANSIENT_ERRNOS = (errno.ENOENT, errno.EINVAL)
"""What creating a file in, or renaming into, a directory being removed reports.

macOS reports EINVAL rather than ENOENT for a file created in a directory being removed.
"""


def _generation(st: os.stat_result) -> Generation:
    return Generation((st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size))


_stamp_lock = threading.Lock()
_last_stamp = 0


def _unique_stamp() -> int:
    """A nanosecond time, at least now, and later than any this process has handed out.

    Every write stamps its file's mtime with one. A filesystem can reuse an inode as soon as a file
    is deleted (ext4 does) and only advances mtimes once per clock tick, so without the stamp a
    generation `(dev, inode, mtime_ns, size)` could come back for a different value, and a stale
    `if_match` would succeed.
    """
    global _last_stamp
    with _stamp_lock:
        _last_stamp = max(time.time_ns(), _last_stamp + 1)
        return _last_stamp


def _set_mtime(fd: int, path: Path, stamp: int) -> None:
    if os.utime in os.supports_fd:
        os.utime(fd, ns=(stamp, stamp))
    else:
        os.utime(path, ns=(stamp, stamp))


_PROBE_STAMP = 1_700_000_000_123_456_789
"""An mtime with every digit significant, to see whether a filesystem keeps nanoseconds."""


def segment_problem(segment: str, *, windows: bool) -> str | None:
    """Why a filesystem can't hold `segment` as one file or directory name, or `None` if it can.

    On every platform the backend's reserved suffix is refused. With `windows=True`, so are the
    names Windows reads as something else: separators, `:` (a drive or stream), other forbidden
    characters, device names such as `NUL` or `com1.txt`, and names ending in `.` or a space, which
    Windows strips.
    """
    if _is_reserved(segment):
        return (
            f"names ending in {RESERVED_SUFFIX!r}, in any case, are reserved by the local backend"
        )
    if not windows:
        return None
    if not _WINDOWS_FORBIDDEN_CHARACTERS.isdisjoint(segment):
        return 'Windows forbids the characters <>:"|?*\\ and control characters in names'
    if segment.split(".")[0].upper() in _WINDOWS_DEVICE_NAMES:
        return "Windows reserves device names such as NUL, CON and COM1"
    if segment.endswith((".", " ")):
        return "Windows strips a trailing '.' or space from names"
    return None


def _is_reserved(name: str) -> bool:
    """Whether `name` is the backend's own, as a filesystem that ignores case would read it."""
    return name.casefold().endswith(RESERVED_SUFFIX)


def _check_segments(path: str) -> None:
    for segment in path.split("/"):
        problem = segment_problem(segment, windows=_WINDOWS)
        if problem is not None:
            raise InvalidKeyError(f"{path!r} can't be stored on this filesystem: {problem}.")


@contextlib.contextmanager
def _key_errors(path: str) -> Generator[None, None, None]:
    """Report a name the filesystem can't hold as an invalid key."""
    try:
        yield
    except OSError as e:
        if e.errno == errno.ENAMETOOLONG:
            raise InvalidKeyError(f"{path!r} is too long for this filesystem.") from e
        raise


def _open_key(file: Path) -> BufferedReader | None:
    """The file at `file` opened for reading, or `None` if it is absent or is not a regular file.

    Opened without blocking, so a FIFO in a key's place reads as absent instead of waiting for a
    writer, as `head` and listings already treat it.
    """
    try:
        fd = os.open(file, os.O_RDONLY | _NONBLOCK | getattr(os, "O_BINARY", 0))
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        return None
    except PermissionError:
        # Windows refuses to open a directory with PermissionError.
        if file.is_dir():
            return None
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            return None
        if _NONBLOCK:
            os.set_blocking(fd, True)
        return open(fd, "rb")
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise


def _read(f: BufferedReader, st: os.stat_result, byte_range: ByteRange | None) -> Found:
    """The part of the open file `f`, whose stat is `st`, that `byte_range` selects."""
    start, end = resolve(byte_range, st.st_size)
    f.seek(start)
    return Found(memoryview(f.read(end - start)), _generation(st), time.time())


def _read_exact_into(f: BufferedReader, out: memoryview) -> None:
    filled = 0
    while filled < len(out):
        n = f.readinto(out[filled:])
        if n == 0:
            raise OSError("The file shrank while it was being read.")
        filled += n


def _stat_key(file: Path) -> os.stat_result | None:
    """The file's stat, or `None` if it is absent or is not a regular file."""
    try:
        st = file.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return st if stat.S_ISREG(st.st_mode) else None


@contextlib.contextmanager
def _directory_lock(directory: Path, *, dir_fd: int | None = None) -> Generator[None, None, None]:
    """Hold the exclusive lock of one directory.

    Every write and delete of a key holds the lock of the key's directory while it checks
    preconditions and renames or unlinks. The lock lives in the directory itself, so two backends
    whose roots overlap use the same lock for the same key. `delete_dir` removes a directory only
    while holding its lock; a waiter that wakes holding the removed lock file tries again.

    Locks are taken ancestor before descendant, never the other way, so they can't deadlock.

    With `dir_fd`, the directory is the one open as `dir_fd`, and `directory` is ignored.

    Raises `_Retry` if the directory is being removed.
    """
    lock_path = directory / _LOCK_NAME if dir_fd is None else _LOCK_NAME
    while True:
        try:
            fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644, dir_fd=dir_fd)
        except NotADirectoryError as e:
            # The directory was removed and a key of the same name written in its place.
            raise _Retry from e
        except OSError as e:
            if e.errno in _TRANSIENT_ERRNOS:
                raise _Retry from e
            raise
        try:
            _lock(fd)
            held = os.fstat(fd)
            try:
                current = os.stat(lock_path, dir_fd=dir_fd)
            except (FileNotFoundError, NotADirectoryError):
                current = None
            if current is not None and (current.st_dev, current.st_ino) == (
                held.st_dev,
                held.st_ino,
            ):
                break
            _unlock(fd)
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)
    try:
        yield
    finally:
        _unlock(fd)
        os.close(fd)


def _replace_if(
    file: Path,
    path: str,
    temp: Path,
    staged: Generation,
    check: Callable[[Generation | None], R | None],
) -> Written | R:
    """Rename `temp` to `file` if `check` lets it. The caller holds the directory's lock.

    `staged` is the generation of `temp`; a rename keeps the inode, mtime and size, so it is the
    generation of the written key too. A directory in the way is a conflict, whatever the
    preconditions, unless it holds no keys; then it gives way.
    """
    if _is_real_directory(file) and not _reclaim(file):
        raise KeyConflictError(f"{path!r} is a directory, so it can't also be a key.")
    st = _stat_key(file)
    refusal = check(None if st is None else _generation(st))
    if refusal is not None:
        return refusal
    try:
        os.replace(temp, file)
    except (IsADirectoryError, PermissionError) as e:
        if _is_real_directory(file):
            # Deletes leave directories behind; one that holds no keys gives way to the key.
            if not _reclaim(file):
                raise KeyConflictError(
                    f"{path!r} is a directory, so it can't also be a key."
                ) from e
            raise _Retry from e
        if isinstance(e, IsADirectoryError):
            raise _Retry from e  # The directory in the way vanished meanwhile.
        raise
    except OSError as e:
        if e.errno in _TRANSIENT_ERRNOS:
            raise _Retry from e
        raise
    return Written(staged)


def _is_real_directory(path: Path) -> bool:
    """Whether `path` is a directory itself, not a symlink to one (a symlink is a key's file)."""
    return path.is_dir() and not path.is_symlink()


def _reclaim(directory: Path) -> bool:
    """Remove `directory` if no key lies under it, and say whether it is gone.

    Only empty directories are removed, with `rmdir`, deepest first, each under its own lock
    (ancestor before descendant). A file anywhere stops it, and so does a writer adding one meanwhile:
    `rmdir` refuses a directory that isn't empty, so a reclaim can never remove a key. Another
    operation can recreate a directory's lock file between its removal and the `rmdir`; then the
    directory is scanned again.
    """
    for _ in range(_WRITE_ATTEMPTS):
        try:
            with _directory_lock(directory):
                with os.scandir(directory) as entries:
                    children = [e for e in entries if e.name != _LOCK_NAME]
                for entry in children:
                    if not entry.is_dir(follow_symlinks=False) or entry.name.endswith(
                        RESERVED_SUFFIX
                    ):
                        return False
                    if not _reclaim(Path(entry.path)):
                        return False
                os.unlink(directory / _LOCK_NAME)
                os.rmdir(directory)
        except (_Retry, FileNotFoundError):
            return True
        except OSError as e:
            if e.errno == errno.ENOTEMPTY:
                continue
            raise
        return True
    return False


def _remove_tree_at(fd: int, parent_fd: int | None, name: str) -> None:
    """`_remove_tree` of the directory open as `fd`, walking by file descriptor.

    Each subdirectory is opened relative to its parent's descriptor and never through a symlink, so
    a directory replaced by a symlink while the walk runs is unlinked as a link, never followed.
    With `parent_fd`, the directory, named `name` in the parent, is removed too.
    """
    try:
        with _directory_lock(Path(), dir_fd=fd):
            with os.scandir(fd) as entries:
                children = [
                    (e.name, e.is_dir(follow_symlinks=False))
                    for e in entries
                    if e.name != _LOCK_NAME
                ]
            for child, is_directory in children:
                if _is_reserved(child):
                    # Below the root, this is a nested backend's staging directory; at the root,
                    # it is this backend's own and stays.
                    if parent_fd is not None:
                        shutil.rmtree(child, dir_fd=fd, ignore_errors=True)
                    continue
                if is_directory:
                    _remove_subtree(fd, child)
                else:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(child, dir_fd=fd)
            if parent_fd is not None:
                os.unlink(_LOCK_NAME, dir_fd=fd)
                try:
                    os.rmdir(name, dir_fd=parent_fd)
                except OSError as e:
                    if e.errno not in (errno.ENOTEMPTY, errno.ENOENT, errno.ENOTDIR):
                        raise
    except (_Retry, FileNotFoundError, NotADirectoryError):
        return  # The directory is already gone.


def _remove_subtree(parent_fd: int, name: str) -> None:
    """Remove the directory `name` in the directory open as `parent_fd`, by descriptor."""
    try:
        fd = os.open(name, _DIRECTORY_FLAGS, dir_fd=parent_fd)
    except FileNotFoundError:
        return
    except OSError as e:
        if e.errno not in _NOT_A_DIRECTORY_HERE:
            raise
        # Replaced by a key or a symlink since the scan: remove the name, never what it points at.
        with contextlib.suppress(FileNotFoundError, IsADirectoryError, PermissionError):
            os.unlink(name, dir_fd=parent_fd)
        return
    try:
        _remove_tree_at(fd, parent_fd, name)
    finally:
        os.close(fd)


def _remove_tree(directory: Path, *, remove_self: bool) -> None:
    """Delete every key under `directory`, and its subdirectories, each under its own lock.

    Walks by path, for platforms without `dir_fd` (Windows); `_remove_tree_at` is used elsewhere.

    The directory's lock is held while its children are removed, and a child's lock is taken while
    the parent's is held (ancestor before descendant), so a writer holding a directory's lock always
    finishes before the directory goes. With `remove_self`, `directory` is removed too, unless a
    concurrent writer has added to it meanwhile; directories aren't keys, so that is not an error.
    """
    try:
        with _directory_lock(directory):
            with os.scandir(directory) as entries:
                children = [e for e in entries if e.name != _LOCK_NAME]
            for entry in children:
                if _is_reserved(entry.name):
                    # Below the root, this is a nested backend's staging directory; at the root,
                    # it is this backend's own and stays.
                    if remove_self:
                        shutil.rmtree(entry.path, ignore_errors=True)
                    continue
                if _is_link_entry(entry):
                    if not entry.is_dir(follow_symlinks=False):
                        with contextlib.suppress(FileNotFoundError):
                            os.unlink(entry.path)  # the link, never what it points at
                    continue  # a junction: left alone
                if entry.is_dir(follow_symlinks=False):
                    _remove_tree(Path(entry.path), remove_self=True)
                else:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(entry.path)
            if remove_self:
                os.unlink(directory / _LOCK_NAME)
                try:
                    os.rmdir(directory)
                except OSError as e:
                    if e.errno != errno.ENOTEMPTY:
                        raise
    except (_Retry, FileNotFoundError, NotADirectoryError):
        return  # The directory is already gone.


class LocalBackend:
    """Keys stored as files under a root directory.

    A write goes to a temporary file in a staging directory under the root and is renamed into
    place, so readers see the old value or the new one, never part of either. The root must not
    span filesystems (no mount points under it), since a rename can't cross one. Writes are not
    synced to disk.

    Writes and deletes hold the lock of the key's directory while they check preconditions and
    rename, which makes conditional writes atomic across threads, processes and backends whose
    roots overlap, on one machine.

    Deleting a key leaves its directory in place, so `list_dir` can report a `Prefix` that holds no
    keys; a later write of a key with that directory's name removes it if no key lies under it. `delete_dir` removes the
    tree bottom-up, taking each directory's lock first, so a write in progress finishes before its
    directory goes; it is not atomic, and a key written while it runs may survive it. A write whose
    directory a concurrent `delete_dir` removes starts over, with a short backoff, up to 64 times.

    Temporary files and lock files end in `RESERVED_SUFFIX` and are never listed. A crash can leave
    staged files behind in the staging directory; they are never read.

    Key names follow the filesystem: on case-insensitive filesystems (the defaults on macOS and
    Windows), keys that differ only in case are the same key, and on macOS so are keys that differ
    only in Unicode normalization.

    Constructing one reads the filesystem but changes nothing: `root` must already be a directory.
    `LocalBackend.create` makes it first.

    Parameters
    ----------
    root
        The directory that holds the keys.

    Raises
    ------
    FileNotFoundError
        If `root` doesn't exist.
    NotADirectoryError
        If `root` is a file.
    """

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self._root = Path(root).resolve()
        if not self._root.is_dir():
            if self._root.exists():
                raise NotADirectoryError(
                    f"The root {str(self._root)!r} is a file, not a directory."
                )
            raise FileNotFoundError(
                f"The root directory {str(self._root)!r} does not exist; "
                "`LocalBackend.create` makes it."
            )
        self._device = self._root.stat().st_dev
        self._probe_lock = threading.Lock()
        self._exact_times: bool | None = None
        self._closed = False

    @classmethod
    def create(cls, root: str | os.PathLike[str]) -> Self:
        """A backend over `root`, making the directory, and any missing parents, if it doesn't
        exist. A root that already exists is used as it is.

        Raises `NotADirectoryError` if `root`, or a parent of it, is a file.
        """
        path = Path(root).absolute()  # once, so a change of working directory can't move it
        try:
            path.mkdir(parents=True, exist_ok=True)
        except FileExistsError:
            raise NotADirectoryError(
                f"The root {str(path)!r} can't be made a directory: it, or a directory above it, is "
                "a file or a dangling symlink."
            ) from None
        return cls(path)

    @property
    def root(self) -> Path:
        """The directory that holds the keys."""
        return self._root

    def __repr__(self) -> str:
        return f"LocalBackend({str(self._root)!r})"

    def __getstate__(self) -> _State:
        return {"root": str(self._root), "device": self._device, "closed": self._closed}

    def __setstate__(self, state: _State) -> None:
        self._root = Path(state["root"])
        self._device = state["device"]
        self._probe_lock = threading.Lock()
        self._exact_times = None
        self._closed = state["closed"]

    # --- Backend

    @property
    def resource_key(self) -> str:
        return "local"

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def writable(self) -> bool:
        return True

    def close(self) -> None:
        """Refuse further operations; operations already running finish."""
        self._closed = True

    # --- paths

    def _file(self, path: str) -> Path:
        # Backend paths follow the key grammar (`Store` joins its root to a checked key); checked
        # again here because the backend is public, and an absolute path or `..` would leave the
        # root.
        check_key(path)
        _check_segments(path)
        return self._root / path

    def _directory(self, directory: str) -> Path:
        if directory == "":
            return self._root
        check_key(directory)
        _check_segments(directory)
        return self._root / directory

    # --- Readable

    def get(self, path: str, byte_range: ByteRange | None) -> Found | Missing:
        with _key_errors(path):
            f = _open_key(self._file(path))
        if f is None:
            return Missing(time.time())
        with f:
            return _read(f, os.fstat(f.fileno()), byte_range)

    def get_if_changed(
        self, path: str, generation: Generation, byte_range: ByteRange | None
    ) -> Found | Missing | Unchanged:
        with _key_errors(path):
            f = _open_key(self._file(path))
        if f is None:
            return Missing(time.time())
        with f:
            st = os.fstat(f.fileno())
            if _generation(st) == generation:
                return Unchanged(generation, time.time())
            return _read(f, st, byte_range)

    def get_ranges(self, path: str, ranges: Sequence[ByteRange]) -> FoundRanges | Missing:
        with _key_errors(path):
            f = _open_key(self._file(path))
        if f is None:
            return Missing(time.time())
        parts: list[memoryview] = []
        with f:
            st = os.fstat(f.fileno())
            for byte_range in ranges:
                start, end = resolve(byte_range, st.st_size)
                f.seek(start)
                parts.append(memoryview(f.read(end - start)))
        return FoundRanges(tuple(parts), _generation(st), time.time())

    def get_into(self, path: str, out: Buffer, byte_range: ByteRange | None) -> Copied | Missing:
        view = byte_view(out, writable=True)
        with _key_errors(path):
            f = _open_key(self._file(path))
        if f is None:
            return Missing(time.time())
        with f:
            st = os.fstat(f.fileno())
            start, end = resolve(byte_range, st.st_size)
            n = end - start
            if n > len(view):
                raise ValueError(f"The output buffer holds {len(view)} bytes; the value has {n}.")
            f.seek(start)
            _read_exact_into(f, view[:n])
        return Copied(n, _generation(st), time.time())

    def head(self, path: str) -> ObjectMetadata | Missing:
        with _key_errors(path):
            st = _stat_key(self._file(path))
        if st is None:
            return Missing(time.time())
        return ObjectMetadata(st.st_size, _generation(st), st.st_mtime)

    # --- Writable

    def put(self, path: str, value: memoryview) -> Written:
        return self._put(path, value, always)

    def put_if_absent(self, path: str, value: memoryview) -> Written | Rejected:
        return self._put(path, value, if_absent)

    def put_if_match(
        self, path: str, value: memoryview, generation: Generation
    ) -> Written | Rejected | Missing:
        self._require_exact_times()
        return self._put(path, value, IfMatch(generation))

    def _put(
        self, path: str, value: memoryview, check: Callable[[Generation | None], R | None]
    ) -> Written | R:
        file = self._file(path)
        last = _Retry()
        with _key_errors(path):
            for attempt in range(_WRITE_ATTEMPTS):
                temp: Path | None = None
                try:
                    temp, staged = self._stage(value)
                    return self._commit(file, path, temp, staged, check)
                except _Retry as retry:
                    last = retry
                    time.sleep(min(1e-4 * 2**attempt, 1e-2))
                finally:
                    if temp is not None:
                        with contextlib.suppress(OSError):
                            temp.unlink(missing_ok=True)
        raise OSError(
            f"Gave up writing {path!r}: a concurrent delete kept removing its directory."
        ) from last.__cause__

    def _require_exact_times(self) -> None:
        """Refuse conditional writes on a filesystem that rounds file times.

        Generations need the nanosecond stamps writes set; a filesystem that rounds them (FAT,
        HFS+, some network filesystems) could hand an old generation out again.
        """
        with self._probe_lock:
            if self._exact_times is None:
                self._exact_times = self._probe_exact_times()
        if not self._exact_times:
            raise UnsupportedOperationError(
                f"The filesystem under {str(self._root)!r} rounds file times, so generations "
                "aren't unique enough for conditional writes."
            )

    def _probe_exact_times(self) -> bool:
        staging = self._root / _STAGING_NAME
        probe = staging / f"probe-{uuid.uuid4().hex}"
        for _ in range(_WRITE_ATTEMPTS):
            try:
                self._ensure_root()
                staging.mkdir(exist_ok=True)
                with open(probe, "xb") as f:
                    _set_mtime(f.fileno(), probe, _PROBE_STAMP)
                    return os.fstat(f.fileno()).st_mtime_ns == _PROBE_STAMP
            except _Retry:
                continue
            except FileNotFoundError as e:
                if e.errno != errno.ENOENT:
                    raise
                continue  # a concurrent delete_dir removed the staging directory
            finally:
                probe.unlink(missing_ok=True)
        raise OSError("Gave up probing file times: a concurrent delete kept removing the root.")

    def _ensure_root(self) -> None:
        """Make the root, and any directories above it, if they are gone, on the filesystem the
        root was on when the backend was made, and never on another.

        An enclosing backend's `delete_dir` can remove the root and the directories above it; a
        write recreates them. If the nearest directory that exists, or the root itself, is now on
        another device (the volume holding the root was unmounted), it raises `FileNotFoundError`
        instead of writing there. Raises `KeyConflictError` if a file is in the way, and `_Retry` if
        a concurrent delete removed a directory it just made.
        """
        missing: list[Path] = []
        path = self._root
        while True:
            try:
                st = os.stat(path)
                break
            except (FileNotFoundError, NotADirectoryError):
                missing.append(path)
                path = path.parent
        if not stat.S_ISDIR(st.st_mode):
            where = "The root" if not missing else f"{str(path)!r}, above the root,"
            raise KeyConflictError(
                f"{where} is now a file (a key of an enclosing store), so the root "
                f"{str(self._root)!r} can't be a directory."
            )
        if st.st_dev != self._device:
            raise FileNotFoundError(
                f"{str(path)!r} is not on the filesystem the root {str(self._root)!r} was on (was "
                "its volume unmounted?); writes never create directories or files on another "
                "filesystem."
            )
        for directory in reversed(missing):
            try:
                directory.mkdir()
            except FileExistsError:
                pass  # a concurrent write made it; a file in its place is found below
            except FileNotFoundError as e:
                raise _Retry from e

    def _make_key_directories(self, directory: Path) -> None:
        """Make `directory` and the directories between the root and it, from the root down, so
        nothing above the root is ever made here (that is `_ensure_root`'s job, with its check)."""
        depth = len(directory.relative_to(self._root).parts)
        for level in reversed([directory, *directory.parents][:depth]):
            level.mkdir(exist_ok=True)

    def _stage(self, value: memoryview) -> tuple[Path, Generation]:
        """Write `value` to a new file in the staging directory, outside every key's directory.

        Raises `_Retry` if a concurrent delete removed the root or the staging directory; see
        `_ensure_root` for a root that is gone.
        """
        staging = self._root / _STAGING_NAME
        temp = staging / uuid.uuid4().hex
        self._ensure_root()
        try:
            staging.mkdir(exist_ok=True)
            with open(temp, "xb") as f:
                try:
                    f.write(value)
                    f.flush()
                    _set_mtime(f.fileno(), temp, _unique_stamp())
                    staged = _generation(os.fstat(f.fileno()))
                except BaseException:
                    # A full disk or an interrupt: the partial file would stay forever.
                    f.close()
                    with contextlib.suppress(OSError):
                        temp.unlink()
                    raise
        except (FileExistsError, NotADirectoryError) as e:
            if self._root.exists() and not self._root.is_dir():
                raise KeyConflictError(
                    f"The root {str(self._root)!r} is now a file (a key of an enclosing store)."
                ) from e
            # `mkdir` saw the directory, then a concurrent delete removed it.
            raise _Retry from e
        except OSError as e:
            if e.errno in _TRANSIENT_ERRNOS:
                raise _Retry from e
            raise
        return temp, staged

    def _has_key_parent(self, file: Path) -> bool:
        """Whether a name between the root and `file` is something no write can turn into a
        directory: a key, a special file, or a dangling symlink."""
        parent = file.parent
        while parent != self._root:
            try:
                st = os.stat(parent)  # one stat: a concurrent delete_dir can't split the answer
            except FileNotFoundError:
                if _is_link(parent):
                    return True  # a dangling symlink
            except NotADirectoryError:
                pass  # a name above it is not a directory; checked next
            except OSError as e:
                if e.errno == errno.ELOOP:
                    return True  # a symlink loop, which no write can turn into a directory
                raise
            else:
                if not stat.S_ISDIR(st.st_mode):
                    return True
            parent = parent.parent
        return False

    def _commit(
        self,
        file: Path,
        path: str,
        temp: Path,
        staged: Generation,
        check: Callable[[Generation | None], R | None],
    ) -> Written | R:
        """Rename `temp` to `file` if `check` lets it, under the lock of `file`'s directory.

        Raises `_Retry` if a concurrent `delete_dir` removed the directory on the way.
        """
        try:
            self._make_key_directories(file.parent)
        except (FileExistsError, NotADirectoryError) as e:
            if self._has_key_parent(file):
                raise KeyConflictError(
                    f"A parent of {path!r} is a key (or a special file or dangling symlink), so it "
                    "can't also be a directory."
                ) from e
            # `mkdir` saw the directory, then a concurrent delete removed it before `mkdir` checked
            # that it was one.
            raise _Retry from e
        except OSError as e:
            if e.errno in _TRANSIENT_ERRNOS:
                raise _Retry from e
            raise
        with _directory_lock(file.parent):
            return _replace_if(file, path, temp, staged, check)

    def delete(self, path: str) -> Deleted | Missing:
        return self._delete(path, always)

    def delete_if_match(self, path: str, generation: Generation) -> Deleted | Rejected | Missing:
        self._require_exact_times()
        return self._delete(path, IfMatch(generation))

    def _delete(
        self, path: str, check: Callable[[Generation | None], R | None]
    ) -> Deleted | Missing | R:
        file = self._file(path)
        with _key_errors(path):
            try:
                with _directory_lock(file.parent):
                    st = _stat_key(file)
                    if st is None:
                        return Missing(time.time())
                    current = _generation(st)
                    refusal = check(current)
                    if refusal is not None:
                        return refusal
                    file.unlink()
            except (_Retry, NotADirectoryError):
                # The key's directory doesn't exist, or a parent is a key: the key is absent.
                return Missing(time.time())
        return Deleted(current)

    def delete_dir(self, directory: str) -> None:
        target = self._directory(directory)
        with _key_errors(directory):
            if _FD_WALK:
                self._delete_dir_by_fd(directory)
            elif target == self._root:
                _remove_tree(self._root, remove_self=False)
            elif not self._through_symlink(target) and target.is_dir():
                _remove_tree(target, remove_self=True)

    def _delete_dir_by_fd(self, directory: str) -> None:
        """`delete_dir`, opening each directory from the root down relative to its parent and never
        through a symlink, so no swap of a directory for a symlink can lead it outside the root."""
        try:
            fd = os.open(self._root, os.O_RDONLY | os.O_DIRECTORY)
        except (FileNotFoundError, NotADirectoryError):
            return
        parent: int | None = None
        try:
            for segment in directory.split("/") if directory else []:
                try:
                    child = os.open(segment, _DIRECTORY_FLAGS, dir_fd=fd)
                except FileNotFoundError:
                    return
                except OSError as e:
                    if e.errno in _NOT_A_DIRECTORY_HERE:
                        return  # a key or a symlink: no directory to delete
                    raise
                if parent is not None:
                    os.close(parent)
                parent, fd = fd, child
            _remove_tree_at(fd, parent, directory.rsplit("/", 1)[-1])
        finally:
            os.close(fd)
            if parent is not None:
                os.close(parent)

    def _through_symlink(self, target: Path) -> bool:
        """Whether `target`, or a directory between the root and it, is a symlink.

        The tree that listings and `delete_dir` walk stops at a symlink to a directory: what lies
        beyond one may lie outside the root, and deleting it could delete data no key names.
        """
        while target != self._root and target != target.parent:
            if _is_link(target):
                return True
            target = target.parent
        return False

    # --- Listable

    def list(self, directory: str) -> Iterator[str]:
        target = self._directory(directory)
        prefix = "" if directory == "" else f"{directory}/"
        with _key_errors(directory):
            if self._through_symlink(target):
                return iter(())
            return iter(list(_walk(target, prefix)))

    def list_dir(self, directory: str) -> Iterator[ListItem]:
        target = self._directory(directory)
        with _key_errors(directory):
            if self._through_symlink(target):
                return iter(())
            try:
                entries = list(os.scandir(target))
            except (FileNotFoundError, NotADirectoryError):
                return iter(())
        return _classify(entries)


def _walk(directory: Path, prefix: str) -> Iterator[str]:
    try:
        entries = list(os.scandir(directory))
    except (FileNotFoundError, NotADirectoryError):
        return
    for entry in entries:
        if _is_reserved(entry.name) or _is_junction_entry(entry):
            continue
        if entry.is_dir(follow_symlinks=False):
            yield from _walk(Path(entry.path), f"{prefix}{entry.name}/")
        elif _is_key_file(entry):
            yield f"{prefix}{entry.name}"


def _classify(entries: list[os.DirEntry[str]]) -> Iterator[ListItem]:
    for entry in entries:
        if _is_reserved(entry.name) or _is_junction_entry(entry):
            continue
        if entry.is_dir(follow_symlinks=False):
            yield Prefix(entry.name)
        elif _is_key_file(entry):
            yield Key(entry.name)


def _is_link(path: Path) -> bool:
    """Whether `path` is a symlink, or a Windows directory junction."""
    try:
        st = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return stat.S_ISLNK(st.st_mode) or _reparse_tag(st) == _IO_REPARSE_TAG_MOUNT_POINT


def _is_junction_entry(entry: os.DirEntry[str]) -> bool:
    """Whether `entry` is a Windows directory junction, which `is_dir(follow_symlinks=False)`
    reports as a directory. Never on other platforms, where checking would cost a `stat`."""
    if not _WINDOWS:
        return False
    try:
        return _reparse_tag(entry.stat(follow_symlinks=False)) == _IO_REPARSE_TAG_MOUNT_POINT
    except OSError:
        return False


def _is_link_entry(entry: os.DirEntry[str]) -> bool:
    return entry.is_symlink() or _is_junction_entry(entry)


def _reparse_tag(st: os.stat_result) -> int:
    tag: int = getattr(st, "st_reparse_tag", 0)
    return tag


def _is_key_file(entry: os.DirEntry[str]) -> bool:
    """Whether `entry` reads as a key: a regular file, or a symlink to one (as `get` reads it).

    A symlink to a directory, a dangling symlink, and special files are neither keys nor
    directories, so listings leave them out.
    """
    try:
        return entry.is_file()
    except OSError:
        return False


if sys.platform == "win32":
    import msvcrt

    def _lock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            except OSError:
                continue
            return

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)
