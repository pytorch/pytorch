from typing import assert_type

import torch


module = torch.nn.Linear(2, 2)
assert_type(module.to(memory_format=torch.channels_last), torch.nn.Linear)
