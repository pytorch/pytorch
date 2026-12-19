import codecs
import itertools
import pickle
from collections.abc import Iterator, Sequence
from typing import Any, Generic, TypeVar

import torch


T = TypeVar("T")


def _tensor_to_bytes(t: torch.Tensor) -> bytes:
    try:
        return t.numpy().tobytes()
    except RuntimeError:
        return bytes(t.tolist())


class SharedList(Sequence, Generic[T]):
    r"""A list-like container whose data is stored in a single :class:`torch.Tensor`.

    When used inside a :class:`~torch.utils.data.Dataset` with
    :class:`~torch.utils.data.DataLoader` workers (``num_workers > 0``),
    ``SharedList`` avoids the copy-on-write memory replication that occurs
    when worker processes read ordinary Python lists from the parent process.
    The backing data is stored in a ``torch.Tensor`` so that PyTorch's
    ``ForkingPickler`` transports it using PyTorch's native sharing strategy
    (respecting :func:`torch.multiprocessing.get_sharing_strategy`, avoiding
    manual ``unlink()`` and ``/dev/shm`` leaks on worker crash), allowing all
    workers to read from shared memory without triggering page copies.

    When every element has exact type ``str``, ``SharedList`` automatically
    uses a zero-pickle UTF-8 byte-buffer fast path; otherwise it falls back
    to pickle serialization for general picklable objects.

    ``SharedList`` snapshots the input data at construction time.  Mutations
    to the original list after construction are not reflected.

    Args:
        data (Iterable): An iterable of items to store. Every item must be
            picklable.
    """

    def __init__(self, data: Sequence | Iterator) -> None:
        self._views: tuple[Any, Any] | None = None
        if isinstance(data, SharedList):
            self._index = data._index.clone()
            self._storage = data._storage.clone()
            self._length = data._length
            self._str_only = data._str_only
            return
        items = list(data)
        if not items:
            self._index = torch.zeros(1, dtype=torch.int64)
            self._storage = torch.empty(0, dtype=torch.uint8)
            self._length = 0
            self._str_only = False
            return
        str_only = all(type(item) is str for item in items)
        if str_only:
            encoded = [item.encode("utf-8") for item in items]
            offsets = list(itertools.accumulate(map(len, encoded), initial=0))
            raw = bytearray().join(encoded)
            self._str_only = True
        else:
            serialized = [pickle.dumps(item) for item in items]
            offsets = list(itertools.accumulate(map(len, serialized), initial=0))
            raw = bytearray().join(serialized)
            self._str_only = False
        self._index = torch.tensor(offsets, dtype=torch.int64)
        if offsets[-1] > 0:
            self._storage = torch.frombuffer(raw, dtype=torch.uint8)
        else:
            self._storage = torch.empty(0, dtype=torch.uint8)
        self._length = len(items)

    def _get_views(self) -> tuple[Any, Any]:
        if self._views is None:
            if self._length == 0 or self._storage.numel() == 0:
                self._views = (None, None)
            else:
                try:
                    self._views = (
                        self._index.numpy(),
                        memoryview(self._storage.numpy()),
                    )
                except (RuntimeError, AttributeError):
                    self._views = (None, None)
        return self._views

    def __getstate__(self) -> dict[str, Any]:
        return {
            "_index": self._index,
            "_storage": self._storage,
            "_length": self._length,
            "_str_only": self._str_only,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._views = None

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int | slice) -> Any:
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(self._length))]
        if idx < 0:
            idx += self._length
        if idx < 0 or idx >= self._length:
            raise IndexError(
                f"index {idx} is out of bounds for SharedList of len {self._length}"
            )
        idx_arr, storage_arr = self._get_views()
        if idx_arr is not None and storage_arr is not None:
            start = idx_arr[idx]
            end = idx_arr[idx + 1]
            if self._str_only:
                return codecs.utf_8_decode(storage_arr[start:end])[0]
            return pickle.loads(storage_arr[start:end])
        start = int(self._index[idx].item())
        end = int(self._index[idx + 1].item())
        if self._str_only:
            return _tensor_to_bytes(self._storage[start:end]).decode("utf-8")
        return pickle.loads(_tensor_to_bytes(self._storage[start:end]))

    def __iter__(self) -> Iterator:
        for i in range(self._length):
            yield self[i]

    def __contains__(self, item: Any) -> bool:
        for x in self:
            if x == item:
                return True
        return False

    def __repr__(self) -> str:
        preview = ", ".join(repr(x) for x in self[:5])
        suffix = ", ..." if self._length > 5 else ""
        return f"SharedList([{preview}{suffix}])"

    def index(self, item: Any, start: int = 0, end: int | None = None) -> int:
        if end is None:
            end = self._length
        for i in range(start, end):
            if self[i] == item:
                return i
        raise ValueError(f"{item!r} is not in SharedList")

    def count(self, item: Any) -> int:
        return sum(1 for x in self if x == item)

    def copy(self) -> "SharedList":
        result = object.__new__(SharedList)
        result._index = self._index.clone()
        result._storage = self._storage.clone()
        result._length = self._length
        result._str_only = self._str_only
        result._views = None
        return result

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SharedList):
            return NotImplemented
        if self._length != other._length or self._str_only != other._str_only:
            return False
        return torch.equal(self._index, other._index) and torch.equal(
            self._storage, other._storage
        )


__all__ = ["SharedList"]
