# flake8: noqa
import torch


module = torch.nn.Linear(2, 2)
module.to(torch.channels_last)  # E: No overload variant of "to" of "Module"
