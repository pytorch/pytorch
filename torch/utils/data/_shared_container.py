import pickle
from collections.abc import Iterator, Sequence
from typing import Any, Generic, TypeVar

import torch


T = TypeVar("T")

_ONE_MB = 1 << 20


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
    when worker processes read ordinary Python lists or dicts from the
    parent process.  The serialized data is stored in a ``torch.Tensor`` so
    that PyTorch's ``ForkingPickler`` automatically places it into shared
    memory (``/dev/shm``), where all workers can read it without triggering
    page copies.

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
            return
        serialized: list[bytes] = [pickle.dumps(item) for item in data]
        offsets = [0]
        for s in serialized:
            offsets.append(offsets[-1] + len(s))
        raw = bytearray(offsets[-1])
        for i, s in enumerate(serialized):
            raw[offsets[i] : offsets[i + 1]] = s
        self._index = torch.tensor(offsets, dtype=torch.int64)
        if offsets[-1] > 0:
            self._storage = torch.frombuffer(raw, dtype=torch.uint8)
        else:
            self._storage = torch.empty(0, dtype=torch.uint8)
        self._length = len(serialized)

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
            return pickle.loads(storage_arr[start:end])
        start = int(self._index[idx].item())
        end = int(self._index[idx + 1].item())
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
        result._views = None
        return result

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SharedList):
            return NotImplemented
        if self._length != other._length:
            return False
        return torch.equal(self._index, other._index) and torch.equal(
            self._storage, other._storage
        )


def to_shared_dataset(dataset, threshold_bytes: int = _ONE_MB):
    """Convert list attributes of a :class:`~torch.utils.data.Dataset`
    to :class:`SharedList` automatically.

    Walks ``dataset.__dict__``, replacing any ``list`` attribute whose
    serialized size exceeds *threshold_bytes* with a shared-memory container.
    Smaller attributes and non-list attributes are left unchanged.

    When used inside a :class:`~torch.utils.data.DataLoader` with
    ``num_workers > 0``, the converted attributes are stored in shared memory
    and shared across worker processes via :mod:`torch.multiprocessing`'s
    ``ForkingPickler`` - eliminating copy-on-write memory replication.

    Args:
        dataset: A :class:`~torch.utils.data.Dataset` instance to inspect.
        threshold_bytes (int): Minimum serialized size (in bytes) required
            before a list is converted.  Default: 1 MiB.

    Returns:
        The same *dataset* instance (modified in-place).

    Example::

        class ImageDataset(Dataset):
            def __init__(self, paths):
                self.paths = paths  # large list
                self.transform = ...  # non-data, skipped


        ds = ImageDataset(paths)
        ds = to_shared_dataset(ds)
        # ds.paths is now a SharedList
    """

    import logging

    logger = logging.getLogger(__name__)

    for attr, value in list(dataset.__dict__.items()):
        if isinstance(value, SharedList):
            continue
        if isinstance(value, list):
            if not value:
                continue
            try:
                if len(value) >= 100:
                    sample = pickle.dumps(value[:100])
                    estimated_size = int((len(sample) / 100) * len(value))
                else:
                    sample = pickle.dumps(value)
                    estimated_size = len(sample)
            except Exception:
                continue
            if estimated_size >= threshold_bytes:
                dataset.__dict__[attr] = SharedList(value)
                logger.info(
                    "to_shared_dataset: converted %s (list, ~%d bytes -> SharedList)",
                    attr,
                    estimated_size,
                )
    return dataset


class SharedTensor:
    """A list-of-tensors backed by a single flat shared-memory buffer.

    Every element is a :class:`torch.Tensor` view into shared storage.
    Unlike :class:`SharedList`, this avoids pickle serialization — data is
    stored directly in a flat ``torch.Tensor`` and indexed by pre-computed
    offsets.  This is intended for datasets that are already tensor-based
    (e.g., preloaded image tensors).

    Args:
        tensors (Iterable[torch.Tensor]): Tensors to store. All must have the
            same ``dtype``.
    """

    def __init__(self, tensors: list[torch.Tensor]) -> None:
        self._index_view: Any = None
        tensors = list(tensors)
        if not tensors:
            self._length = 0
            self._storage = torch.empty(0, dtype=torch.uint8)
            self._index = torch.zeros(1, dtype=torch.int64)
            return
        dtype = tensors[0].dtype
        offsets = [0]
        for t in tensors:
            offsets.append(offsets[-1] + t.numel())
        total = offsets[-1]
        self._storage = torch.empty(total, dtype=dtype)
        for i, t in enumerate(tensors):
            self._storage[offsets[i] : offsets[i + 1]] = t.reshape(-1)
        self._index = torch.tensor(offsets, dtype=torch.int64)
        self._length = len(tensors)
        self._dtype = dtype

    def _get_index_view(self) -> Any:
        if self._index_view is None:
            try:
                self._index_view = self._index.numpy()
            except (RuntimeError, AttributeError):
                self._index_view = None
        return self._index_view

    def __getstate__(self) -> dict[str, Any]:
        return {
            "_index": self._index,
            "_storage": self._storage,
            "_length": self._length,
            "_dtype": self._dtype,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._index_view = None

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx < 0:
            idx += self._length
        if idx < 0 or idx >= self._length:
            raise IndexError(
                f"index {idx} out of range for SharedTensor of len {self._length}"
            )
        idx_view = self._get_index_view()
        if idx_view is not None:
            start = idx_view[idx]
            end = idx_view[idx + 1]
        else:
            start = int(self._index[idx].item())
            end = int(self._index[idx + 1].item())
        return self._storage[start:end]

    def __iter__(self) -> Iterator[torch.Tensor]:
        for i in range(self._length):
            yield self[i]

    def __repr__(self) -> str:
        return f"SharedTensor(len={self._length}, dtype={self._dtype})"


__all__ = ["SharedList", "SharedTensor", "to_shared_dataset"]
