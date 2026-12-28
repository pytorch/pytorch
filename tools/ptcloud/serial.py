"""pytest's plugin for the containers of ptcloud test: it keeps the tests that a worker
asks for, and notes what becomes of them. It is loaded from a directory that holds nothing
else, so it imports nothing of ptcloud's."""

import contextlib
import json
import os
import sys
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any


class _Selection:
    """The tests of the launched file that a session keeps: those with the node ids that a
    shard has or, in a listing, those under the names asked for: all, if none is."""

    def __init__(self, config: Any) -> None:
        self.listing = config.getoption("ptcloud_list")
        # The markers of @periodic and of @periodic(hours=24)
        often = config.getoption("ptcloud_no_periodic")
        self.without = ("periodic", "periodic_daily") if often else ()
        script = os.path.abspath(
            getattr(sys.modules["__main__"], "__file__", None) or ""
        )
        # The file as node ids name it
        self.file = os.path.relpath(script, config.rootpath).replace(os.sep, "/")
        asked = json.loads(Path(config.getoption("ptcloud_names")).read_text())
        # A shard's names are of several files, a listing's of this one, whatever its root
        here = f"{self.file}::"
        own = [name for name in asked if self.listing or name.startswith(here)]
        # A file that runs each test in a process of its own hands pytest that one first
        alone = here + config.invocation_params.args[0].partition("::")[2]
        self.names = dict.fromkeys([alone] if alone in own else own).keys()  # in order
        self.whole = alone == here  # else it can't say which names no test has
        # The classes and functions of the file that the names are of, for pytest to make
        # no other. Not where it is handed a test, first or later: that may be of another
        self.heads = {name.split("::")[1].partition("[")[0] for name in own}
        if any("::" in arg for arg in config.args):
            self.heads = set()
        self.serial: list[str] = []
        self.missing: list[str] | None = None  # None: a test alone doesn't say
        self.named = self.file  # whose tests pytest makes, as it names the file
        self.chosen = False  # whether pytest and its plugins are done picking tests

    def pytest_pycollect_makeitem(self, collector: Any, name: str) -> Any:
        """Leave what no name is of uncollected, but for what a file has generated under
        no plain name: that may hold a :: of its own."""
        wanted = name in self.heads or not name.isidentifier()
        pick = self.heads and collector.nodeid == self.file
        return [] if pick and not wanted else None

    def pytest_collection_modifyitems(
        self, config: Any, items: list[Any]
    ) -> Generator[None, Any, None]:
        """Keep the tests asked for, and note the names that no test has. In a listing a
        name asks for the tests under it, and for a test with any of its parameters. Then
        every other plugin has its turn."""
        kept, dropped, found = [], [], set()
        files = {item.nodeid.partition("::")[0] for item in items}
        if self.file not in files:
            self.named = min(files, default=self.file)
        for item in items:
            covers = {item.nodeid}
            if self.listing:
                covers |= {node.nodeid for node in item.listchain()}
                covers.add(f"{item.parent.nodeid}::{getattr(item, 'originalname', '')}")
                if item.get_closest_marker("serial"):
                    self.serial.append(item.nodeid)
            mine = self.names & covers
            found |= mine
            everything = self.listing and not self.names
            own = item.nodeid.startswith(f"{self.file}::") and (mine or everything)
            own = own and not any(map(item.get_closest_marker, self.without))
            (kept if own else dropped).append(item)
        if self.whole:
            self.missing = [name for name in self.names if name not in found]
        if dropped:
            config.hook.pytest_deselected(items=dropped)
            items[:] = kept
        others = yield
        self.chosen = others.excinfo is None

    def pytest_sessionfinish(self, session: Any, exitstatus: Any) -> None:
        # With --subprocess, the process of each test comes here too: the first has said
        if self.listing and not Path(self.listing).read_text():
            ids = [item.nodeid for item in session.items]
            found: dict[str, Any] = {"ids": ids, "missing": self.missing}
            # What filters left out too, as run_test.py counts those
            found["serial"] = self.serial
            # Another root changes it, or an argument that hands pytest another file
            found["file"] = self.named
            # pytest ends a session that collected with 0, or 5 if it has no tests
            text = json.dumps(found if self.chosen and exitstatus in (0, 5) else {})
            Path(self.listing).write_text(text)


class _Notes:
    """What a pytest process does, a JSON object on each line of a file of its own: which
    test file it is of as it starts, and on which distributed backend; once it has
    collected, the names that no test has (null if it can't say), whether a test is
    there twice, as --flake-finder has it, and on a distributed backend its tests; each
    test's start and end by node id; and pytest's exit status. worker.Process has it as
    read."""

    def __init__(self, directory: str, selection: _Selection) -> None:
        self.selection, self.pid = selection, os.getpid()
        # Named for when it started: a directory lists its processes in that order
        self.path = os.path.join(directory, f"{time.time_ns():020}-{self.pid}")
        self.runs: dict[str, dict[str, Any]] = {}  # of the tests that run now

    def add(self, **record: Any) -> None:
        # Not in a process forked from this one. What can't be written changes no test
        if os.getpid() == self.pid:
            with contextlib.suppress(OSError), open(self.path, "a") as file:
                file.write(json.dumps(record) + "\n")

    def pytest_sessionstart(self, session: Any) -> None:
        writer = session.config.pluginmanager.get_plugin("torchci_report_writer")
        report, backend = getattr(writer, "path", None), os.environ.get("BACKEND", "")
        self.add(file=self.selection.file, report=report, backend=backend)

    def pytest_collection_finish(self, session: Any) -> None:
        ids = [item.nodeid for item in session.items]
        self.add(repeats=len(set(ids)) < len(ids))
        # pytest comes here too if a collector failed, or if something ended it first:
        # then it can't say which tests there are
        if self.selection.chosen and not session.testsfailed:
            self.add(missing=self.selection.missing)
            if os.environ.get("BACKEND"):
                self.add(tests=ids)

    def pytest_runtest_logstart(self, nodeid: str) -> None:
        self.runs[nodeid] = {"outcome": "", "said": "", "at": time.time()}
        self.add(start=nodeid, at=self.runs[nodeid]["at"])

    def pytest_runtest_logreport(self, report: Any) -> None:
        """As torchci's plugin reads a test's reports: its first phase that fails counts,
        and a subtest that fails fails the test. Each try of a test is a run."""
        # A try that is over: newer versions of pytest-rerunfailures tear it down after
        if not (run := self.runs.get(report.nodeid)):
            return
        subtest, expected = hasattr(report, "context"), hasattr(report, "wasxfail")
        if report.when == "call" and not run["outcome"]:
            run["outcome"] = "passed"
        if report.failed or report.outcome == "rerun":
            if run["outcome"] not in ("failed", "error"):
                crash = getattr(report.longrepr, "reprcrash", None)
                run["outcome"] = "failed" if report.when == "call" else "error"
                run["said"] = crash.message if crash else str(report.longrepr)
        elif report.skipped and not subtest and run["outcome"] in ("", "passed"):
            run["outcome"] = "xfailed" if expected else "skipped"
        elif report.when == "call" and expected and not subtest:
            run["outcome"] = "xpassed"
        if report.outcome == "rerun" or report.when == "teardown":
            del self.runs[report.nodeid]
            ms = max(1, round(1000 * (report.stop - run["at"])))
            if not run["outcome"]:  # never called, as with --setup-only: not its time
                run["outcome"], ms = "skipped", 0
            self.add(end=report.nodeid, outcome=run["outcome"], said=run["said"], ms=ms)

    def pytest_sessionfinish(self, session: Any, exitstatus: Any) -> None:
        self.add(status=int(exitstatus))


def pytest_addoption(parser: Any) -> None:
    names = "keep the tests that the node ids in FILE, a JSON list, ask for"
    parser.addoption("--ptcloud-names", metavar="FILE", required=True, help=names)
    parser.addoption("--ptcloud-list", metavar="FILE", help="list the tests in FILE")
    parser.addoption("--ptcloud-notes", metavar="DIR", help="leave a note in DIR")
    parser.addoption("--ptcloud-no-periodic", action="store_true", help="no @periodic")
    # As pytest loads this: what it reads next, a wrong argument of yours, can end it
    for arg in sys.argv:
        if arg.startswith("--ptcloud-list="):
            Path(arg.partition("=")[2]).touch()


def pytest_configure(config: Any) -> None:
    # Here, as ptcloud imports this module where there is no pytest
    # pyrefly: ignore [missing-import]
    import pytest

    # Before the suite's own hooks: a name that its filters leave out is not one that no
    # test has
    pytest.hookimpl(tryfirst=True)(_Selection.pytest_pycollect_makeitem)
    around = pytest.hookimpl(tryfirst=True, hookwrapper=True)
    around(_Selection.pytest_collection_modifyitems)
    # Under no name: one of your -p no: can't keep them from being registered
    selection = _Selection(config)
    config.pluginmanager.register(selection)
    if directory := config.getoption("ptcloud_notes"):
        # After every other plugin has seen the session end
        pytest.hookimpl(trylast=True)(_Notes.pytest_sessionfinish)
        config.pluginmanager.register(_Notes(directory, selection))
