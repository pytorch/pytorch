# flake8: noqa
import torch


module = torch.nn.Linear(2, 2)
module.to(memory_format=torch.channels_last)
module.to(torch.channels_last)  # E: No overload variant of "to" of "Module"
