"""pytest's plugin for the containers of ramjet test. With ``-p tools.ramjet.serial
--ramjet-serial=FILE`` it writes JSON to FILE: ``ids`` (the final collected node
ids after filtering) and ``serial`` (the node ids marked @serialTest, including
those left out by filters, since run_test.py counts them too)."""

import json

# Not in the linter image
# pyrefly: ignore [missing-import]
import pytest


_SERIAL_KEY: pytest.StashKey[list[str]] = pytest.StashKey()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--ramjet-serial",
        metavar="FILE",
        help="write collected and @serialTest node ids as JSON to FILE",
    )


# First, before -k and the like leave tests out: run_test.py counts those too
@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if config.getoption("ramjet_serial"):
        config.stash[_SERIAL_KEY] = [
            item.nodeid for item in items if item.get_closest_marker("serial")
        ]


def pytest_collection_finish(session: pytest.Session) -> None:
    if hasattr(session.config, "workerinput"):
        return
    if path := session.config.getoption("ramjet_serial"):
        data = {
            "ids": [item.nodeid for item in session.items],
            "serial": session.config.stash.get(_SERIAL_KEY, []),
        }
        with open(path, "w") as file:
            json.dump(data, file)
