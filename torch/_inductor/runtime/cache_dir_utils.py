import getpass
import os
import re
import tempfile
from collections.abc import Generator
from contextlib import contextmanager

from torch._environment import is_fbcode


# Factoring out to file without torch dependencies


def cache_dir() -> str:
    env_cache_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    cache_dir = env_cache_dir
    if cache_dir is None:
        cache_dir = default_cache_dir()
    cache_dir = os.path.abspath(cache_dir)
    # This runs on every compile, from any thread, and setting the variable
    # races getenv() in other threads, so only set it when it changes.
    if cache_dir != env_cache_dir:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def relocate_to_cache_dir(path: str) -> str:
    """
    Map a file at <subdir>/<name> under some process's cache_dir() to the same
    file under this process's cache_dir(). A path pickled on one host, e.g. in
    a kernel that another host loads from the FX graph cache, points into the
    cache_dir() of the host that pickled it.
    """
    return os.path.join(cache_dir(), *path.split(os.sep)[-2:])


def default_cache_dir() -> str:
    try:
        username = getpass.getuser()
    except (KeyError, ModuleNotFoundError, OSError):
        getuid = getattr(os, "getuid", None)
        username = f"uid_{getuid()}" if callable(getuid) else "unknown_user"
    sanitized_username = re.sub(r'[\\/:*?"<>|]', "_", username)
    return os.path.join(
        tempfile.gettempdir() if not is_fbcode() else "/var/tmp",
        "torchinductor_" + sanitized_username,
    )


def triton_cache_dir(device: int) -> str:
    if (directory := os.getenv("TRITON_CACHE_DIR")) is not None:
        return directory
    return os.path.join(
        cache_dir(),
        "triton",
        str(device),
    )


@contextmanager
def temporary_cache_dir(directory: str) -> Generator[None, None, None]:
    from torch._inductor.utils import clear_caches

    original = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = directory
    try:
        clear_caches()
        yield
    finally:
        clear_caches()
        if original is None:
            del os.environ["TORCHINDUCTOR_CACHE_DIR"]
        else:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = original
