import sys
from pathlib import Path

import torch


suffix = ".pyd" if sys.platform == "win32" else ".so"
torch.ops.load_library(str(Path(__file__).with_name("_C" + suffix)))
ops = torch.ops.libtorch_agn_2_17
