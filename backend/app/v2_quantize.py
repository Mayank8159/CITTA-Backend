"""CPU dynamic quantization. The tied embedding and final vocabulary projection stay floating point."""

import torch
from torch import nn


def int8(model):
    if model.training or next(model.parameters()).device.type != "cpu":
        raise ValueError("Use CPU evaluation mode")
    return torch.ao.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8, inplace=True
    )
