# Owner(s): ["module: dsl-native-ops"]

import errno
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


CACHE_ROOT = (
    Path(__file__).resolve().parents[2] / "torch" / "_vendor" / "quack" / "cache"
)
if sys.platform == "win32":
    spec = importlib.util.spec_from_file_location(
        "quack_filelock", CACHE_ROOT / "_filelock.py"
    )
    filelock = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(filelock)
else:
    import fcntl as filelock


CACHE_WORKER = """
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

# Only the package initializers and optional GPU dependencies are stubbed.
for name in ("torch", "torch._vendor", "torch._vendor.quack", "torch._vendor.quack.cache",
             "cutlass", "cutlass.cute", "tvm_ffi"):
    module = types.ModuleType(name)
    module.__path__ = [sys.argv[1]] if name == "torch._vendor.quack.cache" else []
    sys.modules[name] = module
    parent, _, child = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], child, module)

for name in ("_filelock", "jit", "async_compile"):
    if name == "_filelock" and sys.platform != "win32":
        continue
    fullname = "torch._vendor.quack.cache." + name
    spec = importlib.util.spec_from_file_location(fullname, Path(sys.argv[1]) / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[fullname] = module
    setattr(sys.modules["torch._vendor.quack.cache"], name, module)
    spec.loader.exec_module(module)
jit = sys.modules["torch._vendor.quack.cache.jit"]
async_compile = sys.modules["torch._vendor.quack.cache.async_compile"]
filelock = jit.fcntl
if async_compile.fcntl is not filelock:
    raise AssertionError("cache callers must use the same flock implementation")
if sys.platform == "win32":
    if "fcntl" in sys.modules:
        raise AssertionError("Windows cache imports must not require fcntl")
elif filelock is not sys.modules["fcntl"]:
    raise AssertionError("Unix cache callers must keep native fcntl")

path, exclusive, action, timeout = sys.argv[2:]
if action == "executor":
    os.environ.pop("QUACK_ARCH", None)
    os.environ.pop("CUTE_DSL_ARCH", None)
    executor = async_compile._make_executor(1)
    try:
        print(json.dumps({"start_method": executor._mp_context.get_start_method()}))
    finally:
        executor.shutdown()
else:
    lock = jit.FileLock(Path(path), exclusive == "True", float(timeout))
    if action in ("try", "exception"):
        start = time.monotonic()
        acquired = False
        try:
            with lock:
                acquired = True
                if action == "exception":
                    raise ValueError("body failed")
        except ValueError as exc:
            if str(exc) != "body failed":
                raise
        except RuntimeError as exc:
            if not str(exc).startswith("Timed out waiting for lock:"):
                raise
        print(json.dumps({
            "acquired": acquired,
            "writer": async_compile._flock_held_exclusively(path),
            "elapsed": time.monotonic() - start,
            "fd": lock._fd,
        }))
    else:
        with lock:
            print("locked", flush=True)
            sys.stdin.readline()
            if action == "exit":
                os._exit(0)
"""


@instantiate_parametrized_tests
class TestQuackFileLock(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.lock_path = Path(directory.name) / "cache.lock"

    def _worker_command(self, exclusive=False, action="try", timeout=0.2):
        return [
            sys.executable,
            "-I",
            "-B",
            "-c",
            CACHE_WORKER,
            str(CACHE_ROOT),
            str(self.lock_path),
            str(exclusive),
            action,
            str(timeout),
        ]

    def _try_in_subprocess(self, exclusive, timeout=0.2, action="try"):
        result = subprocess.run(
            self._worker_command(exclusive, action=action, timeout=timeout),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    @parametrize("held_exclusive", [False, True])
    @parametrize("requested_exclusive", [False, True])
    def test_cross_process_locking(self, held_exclusive, requested_exclusive):
        with open(self.lock_path, "a+b") as holder:
            mode = filelock.LOCK_EX if held_exclusive else filelock.LOCK_SH
            filelock.flock(holder, mode | filelock.LOCK_NB)
            result = self._try_in_subprocess(requested_exclusive)
            self.assertEqual(
                result["acquired"], not (held_exclusive or requested_exclusive)
            )
            self.assertEqual(result["writer"], held_exclusive)
            self.assertEqual(result["fd"], -1)
            self.assertLess(result["elapsed"], 5)
        self.assertTrue(self._try_in_subprocess(requested_exclusive)["acquired"])
        self.assertEqual(self.lock_path.stat().st_size, 0)

    @parametrize("exclusive", [False, True])
    def test_timeout(self, exclusive):
        with open(self.lock_path, "a+b") as holder:
            filelock.flock(holder, filelock.LOCK_EX | filelock.LOCK_NB)
            result = self._try_in_subprocess(exclusive, timeout=0.1)
            self.assertFalse(result["acquired"])
            self.assertTrue(result["writer"])
            self.assertEqual(result["fd"], -1)
            self.assertGreaterEqual(result["elapsed"], 0.08)
            self.assertLess(result["elapsed"], 5)

    @parametrize("action", ["release", "exit"])
    def test_release_and_process_exit(self, action):
        with subprocess.Popen(
            self._worker_command(True, action=action, timeout=5),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as process:
            try:
                self.assertEqual(process.stdout.readline().strip(), "locked")
                with open(self.lock_path, "a+b") as reader:
                    with self.assertRaises(BlockingIOError) as error:
                        filelock.flock(reader, filelock.LOCK_SH | filelock.LOCK_NB)
                    self.assertEqual(error.exception.errno, errno.EAGAIN)
                _, stderr = process.communicate(input="\n", timeout=30)
                self.assertEqual(process.returncode, 0, stderr)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=30)
        self.assertTrue(self._try_in_subprocess(True)["acquired"])

    def test_context_exception_releases_lock(self):
        result = self._try_in_subprocess(True, action="exception")
        self.assertTrue(result["acquired"])
        self.assertFalse(result["writer"])
        self.assertEqual(result["fd"], -1)
        self.assertTrue(self._try_in_subprocess(True)["acquired"])

    def test_unlock_is_idempotent(self):
        with open(self.lock_path, "a+b") as holder:
            filelock.flock(holder, filelock.LOCK_UN)
            filelock.flock(holder, filelock.LOCK_EX | filelock.LOCK_NB)
            filelock.flock(holder, filelock.LOCK_UN)
            filelock.flock(holder, filelock.LOCK_UN)
            self.assertTrue(self._try_in_subprocess(True)["acquired"])

    def test_invalid_descriptor_is_not_contention(self):
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR)
        os.close(fd)
        with self.assertRaises(OSError):
            filelock.flock(fd, filelock.LOCK_EX | filelock.LOCK_NB)

    @unittest.skipUnless(sys.platform == "win32", "requires Windows locking APIs")
    @parametrize("operation", [0, 4, 3, 10, 17])
    def test_invalid_operation(self, operation):
        with open(self.lock_path, "a+b") as holder:
            with self.assertRaisesRegex(ValueError, "Specify exactly one"):
                filelock.flock(holder, operation)

    @unittest.skipUnless(sys.platform == "win32", "requires Windows locking APIs")
    @parametrize("operation", ["acquire", "release"])
    @parametrize("error_code", [33, 5, 6])
    def test_windows_lock_errors(self, operation, error_code):
        target = "LockFileEx" if operation == "acquire" else "UnlockFileEx"
        mode = filelock.LOCK_EX if operation == "acquire" else filelock.LOCK_UN
        with (
            open(self.lock_path, "a+b") as holder,
            mock.patch.object(filelock._kernel32, target, return_value=0),
            mock.patch.object(
                filelock.ctypes, "get_last_error", return_value=error_code
            ),
        ):
            if operation == "acquire" and error_code == 33:
                with self.assertRaises(BlockingIOError) as error:
                    filelock.flock(holder, mode | filelock.LOCK_NB)
                self.assertEqual(error.exception.errno, errno.EAGAIN)
            else:
                with self.assertRaises(OSError) as error:
                    filelock.flock(holder, mode | filelock.LOCK_NB)
                self.assertEqual(error.exception.winerror, error_code)

    @parametrize("start_method", [None, "spawn", "forkserver"])
    def test_async_start_method(self, start_method):
        env = os.environ.copy()
        env.pop("QUACK_ASYNC_COMPILE_START", None)
        if start_method is not None:
            env["QUACK_ASYNC_COMPILE_START"] = start_method
        result = subprocess.run(
            self._worker_command(action="executor"),
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        if sys.platform == "win32" and start_method == "forkserver":
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("cannot find context for 'forkserver'", result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
            default = "spawn" if sys.platform == "win32" else "forkserver"
            self.assertEqual(
                json.loads(result.stdout)["start_method"], start_method or default
            )


if __name__ == "__main__":
    run_tests()
