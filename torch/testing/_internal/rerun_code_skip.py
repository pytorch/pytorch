# mypy: allow-untyped-defs
"""Skips that rerun-disabled-tests runs instead of skipping.

A helper marks a test by passing ``rerun_when_disabled`` (default false)
into ``lazy_skip_if`` or ``_static_skip_if``, or by calling
``mark_rerun_code_skip`` itself. The default is false, so a skip stays
skipped unless that helper opts in.

In rerun-disabled-tests mode a marked test runs even though it is not in the
disabled-tests JSON. test/conftest.py reports its skip reason as the
``code_skip`` JUnit property, and tools/stats/check_disabled_tests.py uploads
those results to their own collection.
"""

import functools
import os


RUN_CODE_SKIPS = os.getenv("PYTORCH_TEST_RERUN_DISABLED_TESTS", "0") == "1"

# (reason, condition) pairs, one per stacked decorator. functools.wraps copies
# them onto outer wrappers such as instantiate_test.
_MARK_ATTR = "__pt_rerun_code_skips__"


def _forwarding_wrapper(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


def mark_rerun_code_skip(fn, reason, condition):
    """Mark ``fn`` so rerun-disabled-tests runs it while ``condition()`` is true.

    ``condition`` is checked when the mark is read, not at import, since some
    conditions (e.g. the ROCm arch) initialize the GPU.
    """
    # Decorators are often applied to a function shared by several tests
    # (OpInfo variants, device classes), so mark a fresh wrapper instead.
    marked = fn if isinstance(fn, type) else _forwarding_wrapper(fn)
    setattr(marked, _MARK_ATTR, (*getattr(fn, _MARK_ATTR, ()), (reason, condition)))
    return marked


def _condition_holds(condition, cls) -> bool:
    code = getattr(condition, "__code__", None)
    if code is not None and code.co_argcount >= 1:
        return bool(condition(cls))
    return bool(condition())


def rerun_code_skip_reason(fn, cls):
    """The reason rerun-disabled-tests runs this test, or None if it does not."""
    for obj in (fn, cls):
        for reason, condition in getattr(obj, _MARK_ATTR, ()):
            if _condition_holds(condition, cls):
                return reason
    return None
