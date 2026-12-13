# Owner(s): ["oncall: export"]

from torch.testing._internal import hop_opinfo_tests
from torch.testing._internal.common_utils import run_tests


hop_opinfo_tests.register_export_tests(globals())

if __name__ == "__main__":
    run_tests()
