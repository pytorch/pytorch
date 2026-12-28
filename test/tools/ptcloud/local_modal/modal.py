"""Modal on this machine, as far as ptcloud uses it: images, volumes, queues and sandboxes
are directories under $LOCAL_MODAL, and a container is a process that serves its calls
from a copy of the image. A builder runs a build's git commands, and $LOCAL_BUILD in place
of each of its other steps."""

import contextlib
import json
import multiprocessing
import os
import pickle
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import replace
from datetime import datetime, UTC
from decimal import Decimal
from multiprocessing.managers import BaseManager
from pathlib import Path
from types import SimpleNamespace
from typing import Any


__version__ = os.environ.get("LOCAL_VERSION", "1.7.1")
UPSTREAM = "https://github.com/pytorch/pytorch.git"
Error = type("Error", (Exception,), {"__module__": "modal.exception"})
ConflictError = type("ConflictError", (Error,), {"__module__": "modal.exception"})
ImageBuildError = type("ImageBuildError", (Error,), {"__module__": "modal.exception"})
NotFoundError = type("NotFoundError", (Error,), {"__module__": "modal.exception"})
ResourceExhaustedError = type(
    "ResourceExhaustedError", (Error,), {"__module__": "modal.exception"}
)
exception = SimpleNamespace(
    ConflictError=ConflictError,
    Error=Error,
    ImageBuildError=ImageBuildError,
    NotFoundError=NotFoundError,
    ResourceExhaustedError=ResourceExhaustedError,
)
config = SimpleNamespace(config={"token_id": "ak-1"})


def _place(object_id: str) -> Path:
    return Path(os.environ["LOCAL_MODAL"], object_id)


def _new(kind: str) -> str:
    object_id = f"{kind}-{uuid.uuid4().hex[:12]}"
    _place(object_id).mkdir(parents=True)
    return object_id


def _asked(what: str, options: dict[str, Any]) -> None:
    """Write down the size that is asked for, for whom, and when it is to end by itself."""
    if "LOCAL_MODAL" not in os.environ:
        return
    names = ["cpu", "gpu", "idle_timeout", "max_containers", "memory"]
    names += ["name", "scaledown_window", "tags", "timeout"]
    said = [f"{name}={options[name]}" for name in names if options.get(name)]
    with open(_place("asked"), "a") as file:
        file.write(f"{' '.join([what, *said])}\n")


def _put(local: Any, root: Path, remote: str) -> None:
    """Copy a file to where a container or a sandbox with this root has it."""
    place = Path(f"{root}{remote}")
    place.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(local, place)


def _copy(source: Path, target: Path) -> None:
    copy = ["cp", "-a", "--reflink=auto", f"{source}/.", str(target)]
    subprocess.run(copy, check=True)


class Image:
    def __init__(self, object_id: str = "") -> None:
        self.object_id, self.files = object_id, []

    from_id = classmethod(lambda cls, object_id: cls(object_id))
    from_registry = classmethod(lambda cls, ref: cls())

    def add_local_file(self, local: str, remote: str) -> "Image":
        self.files.append((local, remote))
        return self

    def __getattr__(self, layer: str) -> Any:  # no other layer changes anything here
        return lambda *args, **options: self

    def load(self) -> None:
        """What Modal does before it starts anything: a missing image shows here."""
        if self.object_id and not _place(self.object_id).exists():
            raise NotFoundError(f"Image {self.object_id} not found")
        if not self.object_id and "LOCAL_NOT_PUSHED" in os.environ:
            raise ImageBuildError("Image build for im-1 failed with the exception: ...")

    def unpack(self, root: Path) -> None:
        if self.object_id:
            _copy(_place(self.object_id), root)
        for local, remote in self.files:
            _put(local, root, remote)


class Queue:
    def __init__(self, object_id: str) -> None:
        self.object_id, self.place = object_id, _place(object_id)

    from_id = classmethod(lambda cls, object_id: cls(object_id))

    @classmethod
    @contextlib.contextmanager
    def ephemeral(cls) -> Iterator["Queue"]:
        yield cls(_new("qu"))

    def put(self, item: Any, block: bool = True) -> None:
        name = f"{time.time_ns()}-{uuid.uuid4().hex}"
        Path(self.place, f".{name}").write_bytes(pickle.dumps(item))
        Path(self.place, f".{name}").rename(self.place / name)

    def get_many(self, n: int, block: bool = True) -> list[Any]:
        there = sorted(self.place.glob("[0-9]*"))[:n]
        items = [pickle.loads(path.read_bytes()) for path in there]
        for path in there:
            path.unlink()
        return items


class Volume:
    def __init__(self, name: str) -> None:
        self.place = _place(name)
        self.listdir = SimpleNamespace(aio=self._listdir)
        self.read_file = SimpleNamespace(aio=self._read_file)

    from_name = classmethod(lambda cls, name, **options: cls(name))

    async def _listdir(self, path: str) -> list[Any]:
        if not (place := Path(self.place, path)).is_dir():
            raise NotFoundError(path)
        files = [(f"{path}/{f.name}", f.stat()) for f in sorted(place.iterdir())]
        return [SimpleNamespace(path=name, mtime=int(s.st_mtime)) for name, s in files]

    async def _read_file(self, path: str) -> AsyncIterator[bytes]:
        yield Path(self.place, path).read_bytes()

    @contextlib.asynccontextmanager
    async def batch_upload(self) -> AsyncIterator["Volume"]:
        yield self

    def put_file(self, file: Any, path: str) -> None:
        if (place := Path(self.place, path)).exists():
            raise FileExistsError(path)
        place.parent.mkdir(parents=True, exist_ok=True)
        place.write_bytes(file.read())
        os.utime(place, (time.time(), time.time()))  # which a test may have set


class Workspace:
    @staticmethod
    def from_context() -> Any:
        named = {"cpu_hour_cost": "0.04", "mem_gib_hour_cost": "0.01"}
        rates = {f"{name}_sandbox": price for name, price in named.items()}
        rates |= {**named, "gpu_hour_cost_l4": "0.8", "gpu_hour_cost_t4": "0.6"}
        rates = {name: Decimal(price) for name, price in rates.items()}
        who = {"token_id": "ak-1", "username": "someone", "user_id": "us-1"}

        async def tokens() -> list[Any]:
            return [SimpleNamespace(**who), SimpleNamespace(token_id="ak-2")]

        def ask() -> dict[str, Decimal]:
            workspace.name = os.environ.get("LOCAL_WORKSPACE", "local")
            return rates

        workspace = SimpleNamespace(
            name=None,  # as with Modal's, until something is asked of it
            billing=SimpleNamespace(rates=ask),
            member_tokens=SimpleNamespace(list=SimpleNamespace(aio=tokens)),
        )
        return workspace


class Sandbox:
    """Its files are those of an image, under its own directory."""

    def __init__(self, object_id: str) -> None:
        self.object_id, self.place = object_id, _place(object_id)
        self.root, self.filesystem = self.place / "root", self

    @classmethod
    def create(cls, *, image: Image, runtime: str = "", **options: Any) -> "Sandbox":
        image.load()
        sandbox = cls(_new("sb"))
        _asked("sandbox", options)
        if away := os.environ.get("LOCAL_GONE"):  # a file that you move away meanwhile
            os.unlink(away)
        Path(sandbox.root, "pytorch").mkdir(parents=True)
        image.unpack(sandbox.root)
        if runtime:
            (sandbox.place / "builder").touch()
        return sandbox

    @classmethod
    def from_id(cls, object_id: str) -> "Sandbox":
        return cls(object_id)

    def exec(
        self, *args: str, workdir: str = "/", env: Any = None, **options: Any
    ) -> Any:
        if (size := sum(map(len, args))) > 2**16:
            raise Error(f"Total length of CMD arguments cannot exceed 65536: {size}")
        here = f"{self.root}/pytorch"
        # A scratch file of this machine is one of the sandbox's only if it was copied
        tmp = os.environ["TMPDIR"]
        command = [arg.replace(tmp, f"{self.root}{tmp}") for arg in args]
        if (self.place / "builder").exists():
            step = command[-1].replace(UPSTREAM, os.environ["LOCAL_UPSTREAM"])
            step = step.replace("/pytorch", here)
            if not re.search(r"git (clone|fetch|checkout) ", step):
                step = os.environ.get("LOCAL_BUILD", "true")
            command = ["bash", "-c", step]
            if "git clone" in step:
                shutil.rmtree(here)
                workdir = "/"
        pipes = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
        pipes |= {"stdin": subprocess.DEVNULL, "text": options.get("text", True)}
        where = {"cwd": workdir.replace("/pytorch", here, 1), "start_new_session": True}
        env = {**os.environ, **(env or {}), "LOCAL_SANDBOX": self.object_id}
        return subprocess.Popen(command, env=env, **pipes, **where)

    def copy_from_local(self, local: Any, remote: str) -> None:
        _put(local, self.root, remote)

    def copy_to_local(self, remote: str, local: Any) -> None:
        """The list of what the build read, which a script beside it would have written."""
        if not [*Path(f"{self.root}{remote}").parent.glob("*.py")]:
            raise FileNotFoundError(remote)
        Path(local).write_text(os.environ["LOCAL_BUILD_READ"])

    def snapshot_filesystem(self, **options: Any) -> Image:
        image = Image(_new("im"))
        _copy(self.root, _place(image.object_id))
        return image

    def poll(self) -> int | None:
        if not self.place.exists():  # as Modal does: from_id asks nothing
            raise NotFoundError(self.object_id)
        return 0 if (self.place / "ended").exists() else None

    def _experimental_stats(self) -> Any:
        """Modal tells no cost at first."""
        since = datetime.fromtimestamp(self.root.stat().st_mtime, UTC)
        cost = Decimal("0.1234") if (self.place / "measured").exists() else None
        (self.place / "measured").touch()
        return SimpleNamespace(since=since, cost=cost)

    def terminate(self) -> None:
        (self.place / "ended").touch()
        _sweep([f"LOCAL_SANDBOX={self.object_id}"])


def _kill(pids: list[int]) -> None:
    """End containers by their processes, each with all that it started."""
    for pid in pids:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGKILL)
    _sweep([f"LOCAL_PID={pid}" for pid in pids])


def _sweep(marks: list[str]) -> None:
    """End every process that has one of these in its environment, with its group."""
    left = bool(marks)
    while left:  # one may be starting another
        left = False
        for path in Path("/proc").glob("[0-9]*/environ"):
            with contextlib.suppress(OSError):
                if any(f"{mark}\0".encode() in path.read_bytes() for mark in marks):
                    group = os.getpgid(int(path.parent.name))
                    os.killpg(group, signal.SIGKILL)
                    left = True


def _boot(root: str, env: dict[str, str], gpu: bool) -> None:
    """In a container's process: its /pytorch and ptcloud's files are under root."""
    os.setsid()
    os.environ.clear()
    os.environ.update(env, LOCAL_PID=str(os.getpid()))
    from tools.ptcloud import worker

    worker.ROOT = root + worker.ROOT
    os.environ[worker.RUN_DIR] = root + os.environ[worker.RUN_DIR]
    worker.in_use = lambda: int(env.get("LOCAL_IN_USE", "2048"))
    mib = env.get("LOCAL_GPU_MIB", "1234")
    worker.GPU_MEMORY = f"echo {mib}" if gpu else "no-nvidia-smi"
    # How long a listing takes sets how shards are cut: no longer on a busy machine
    answer = worker.Worker.answer
    worker.Worker.answer = lambda *a, **kw: replace(answer(*a, **kw), seconds=1.0)
    # All machines are as fast as most, except the first one with LOCAL_SLOW: it is ten times
    # slower, and has a file by which tests can tell
    slow = _place("slow")
    if first := "LOCAL_SLOW" in env and not slow.exists():
        slow.touch()
        Path(root, "pytorch/test/slow").touch()
    worker.pace = lambda: 1.0 if first else 0.1
    for name, value in json.loads(env["LOCAL_LIMITS"]).items():
        setattr(worker, name, value)


def _enter(cls: type) -> Any:
    worker = cls()
    for name in dir(cls):
        if hasattr(getattr(cls, name), "enters"):
            getattr(worker, name)()
    return worker


class _Containers(BaseManager):
    """A process of its own, which has a thread for each of its callers."""


_Containers.register("worker", _enter)


class Cls:
    """A class that is to run in containers of at most so many calls at once each."""

    def __init__(self, options: dict[str, Any], wrapped: Any) -> None:
        self.options, self.wrapped = options, wrapped
        self.inputs = getattr(wrapped, "inputs", 1)
        self.most = options["max_containers"] or 100
        self.up: dict[Path, _Containers] = {}  # by their directories
        self.free: queue.Queue[Any] = queue.Queue()
        self.lock = threading.Lock()
        self.stopped = False

    def __call__(self) -> Any:
        return SimpleNamespace(collect=Method(self, "collect"), run=Method(self, "run"))

    def boot(self) -> Any:
        object_id = _new("ta")
        self.options["image"].unpack(_place(object_id))
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("PYTORCH_", "TORCH"))
        }
        env |= {**self.options["env"], "MODAL_TASK_ID": object_id}
        env["CUDA_VISIBLE_DEVICES"] = ""  # whatever this machine has
        container = _Containers(ctx=multiprocessing.get_context("spawn"))
        gpu = self.options["gpu"] is not None
        container.start(_boot, (str(_place(object_id)), env, gpu))
        Path(_place(object_id), "pid").write_text(str(container._process.pid))
        self.up[_place(object_id)] = container
        if self.stopped:  # while it started
            os.killpg(container._process.pid, signal.SIGKILL)
        worker = container.worker(self.wrapped)
        worker.place = _place(object_id)
        return worker

    def call(self, method: str, args: Any, kwargs: Any) -> Any:
        with self.lock:
            if self.free.empty() and len(self.up) < self.most:
                worker = self.boot()
                for _ in range(self.inputs):
                    self.free.put(worker)
            worker = self.free.get()
            if self.stopped:
                self.free.put(None)  # for the next that waits
                raise Error("the app is stopped")
        try:
            answer = getattr(worker, method)(*args, **kwargs)
        except (EOFError, ConnectionError):  # its process is gone
            if not (worker.place / "stopped").exists():
                raise Error("the container died") from None
            self.up.pop(worker.place, None)
            return self.call(method, args, kwargs)
        self.free.put(worker)
        return answer


class Method:
    def __init__(self, cls: Cls, name: str) -> None:
        self.cls, self.name = cls, name
        self.autoscaler = SimpleNamespace(update=self.update)

    def update(self, *, max_containers: int) -> None:
        _asked("limit", {"max_containers": max_containers})
        self.cls.most = max_containers

    def get_current_stats(self) -> Any:
        return SimpleNamespace(num_total_runners=len(self.cls.up))

    def starmap(
        self,
        calls: Any,
        *,
        kwargs: Any = None,
        order_outputs: bool = True,
        return_exceptions: bool = False,
    ) -> Iterator[Any]:
        shared: queue.Queue[Any] = queue.Queue()
        backs = [queue.Queue() if order_outputs else shared for _ in calls]

        def one(args: Any, back: queue.Queue[Any]) -> None:
            try:
                back.put(self.cls.call(self.name, args, kwargs or {}))
            except Exception as error:
                back.put(error)

        for sent in zip(calls, backs):  # Ctrl-C waits for none of them
            threading.Thread(target=one, args=sent, daemon=True).start()
        for back in backs:
            answer = back.get()
            if isinstance(answer, Exception) and not return_exceptions:
                raise answer
            yield answer


class App:
    def __init__(self, name: str, **options: Any) -> None:
        self.name = name
        self.tags: dict[str, str] = dict(options.get("tags") or {})
        self.classes: list[Cls] = []

    lookup = classmethod(lambda cls, name, **options: cls(name))

    def cls(self, **options: Any) -> Callable[[Any], Cls]:
        def made(wrapped: Any) -> Cls:
            _asked("class", options)
            self.classes.append(Cls(options, wrapped))
            return self.classes[-1]

        return made

    @contextlib.contextmanager
    def run(self) -> Iterator["App"]:
        from tools.ptcloud import progress

        _asked("app", {"name": self.name, "tags": self.tags})
        progress.POLL_SECONDS = 0.2  # a terminal then shows even what takes a second
        for cls in self.classes:
            cls.options["image"].load()
        try:
            yield self
        except KeyboardInterrupt:
            pass  # as Modal does
        finally:
            self.stop()

    def stop(self) -> None:
        """End its containers, each with all that it started. It takes no more calls."""
        for cls in self.classes:
            cls.stopped = True
            cls.free.put(None)
        _kill([one._process.pid for cls in self.classes for one in [*cls.up.values()]])

    def get_dashboard_url(self) -> str:
        return "https://modal.example/ap-1"


def _marked(name: str, value: Any) -> Callable[[Any], Any]:
    def mark(wrapped: Any) -> Any:
        setattr(wrapped, name, value)
        return wrapped

    return mark


enter = lambda: _marked("enters", True)  # noqa: E731
method = lambda: lambda wrapped: wrapped  # noqa: E731
concurrent = lambda *, max_inputs: _marked("inputs", max_inputs)  # noqa: E731

if __name__ == "__main__":
    *command, object_id = sys.argv[1:]
    if command != ["container", "stop", "--yes"]:
        sys.exit(f"not here: {command}")
    print("stopped")  # nothing of this belongs in a run's output
    place = _place(object_id)
    (place / "stopped").touch()
    _kill([int((place / "pid").read_text())])
