"""Known-failure code skips under rerun-disabled-tests, run by TestRerunCodeSkipCollection
in test/test_testing.py. Its disabled-tests JSON lists test_listed for all platforms and
test_code_skip_disabled_elsewhere for Windows only, and test_code_skip_also_listed
for every platform."""

import unittest

from torch.testing._internal.common_utils import (
    lazy_skip_if,
    run_tests,
    TestCase,
)


def _rerun_skip(condition, reason):
    return lazy_skip_if(condition, reason, rerun_when_disabled=True)


class TestCodeSkipSuite(TestCase):
    @_rerun_skip(lambda: True, "known failure")
    def test_code_skip_passes(self):
        pass

    @_rerun_skip(lambda: True, "known failure")
    def test_code_skip_fails(self):
        self.fail("still failing")

    @_rerun_skip(lambda: True, "known failure")
    @unittest.skip("capability skip")
    def test_code_skip_capability_skip(self):
        pass

    @_rerun_skip(lambda: True, "known failure")
    def test_code_skip_disabled_elsewhere(self):
        pass

    @_rerun_skip(lambda: True, "known failure")
    def test_code_skip_also_listed(self):
        pass

    @_rerun_skip(lambda: False, "known failure elsewhere")
    def test_known_failure_elsewhere(self):
        pass

    def test_listed(self):
        pass

    def test_not_listed(self):
        pass


@_rerun_skip(lambda: True, "class known failure")
class TestCodeSkipSuiteClass(TestCase):
    def test_in_known_failure_class(self):
        pass


if __name__ == "__main__":
    run_tests()
