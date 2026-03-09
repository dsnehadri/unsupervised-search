import os
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
import yaml

from batcher import loadDataFromH5
from model import StepLightning
from model_blocks import (Encoder, DNN_block, AttnBlock,
                          pairwise, x_to_p4, ms_from_p4s, get_mse)

# turns the batch normalization, which is just a constant at inference time, into a single linear operation
def fuse_bn_into_linear(linear, bn):
    """
    BN : y = gamma * (x - mu) / sqrt(var + eps) + beta
    rewritten as : y = diag(inv_std) @ x + bn_bias
    then combined with linear: out = W @ y + b
    W_new = W @ diag(inv_std)
    b_new = W @ bn_bias + b
    """

    with torch.no_grad():
        gamma = bn.weight
        beta = bn.bias
        mu = bn.running_mean
        var = bn.running_var
        eps = bn.eps
        inv_std = gamma / torch.sqrt(var + eps)
        bn_bias = beta - inv_std * mu

        linear.weight.data = linear.weight.data * inv_std.unsqueeze(0)
        if linear.bias is not None:
            linear.bias.data = linear.bias.data + linear.weight.data @ bn_bias
        else:
            linear.bias = nn.Parameter(linear.weight.data @ bn_bias)

    bn.weight.data.fill_(1.00)
    bn.bias.data.fill_(0)
    bn.running_mean.fill_(0)
    bn.running_var.fill(1.0)
    bn.eps(0)

def fuse_all_batchnorms(encoder):
    """find every DNN_block with input_bn and fold it"""
    for name, module in encoder.named_modules():
        if isinstance(module, DNN_block) and module.input_bn is not None:
            first_linear = module.net[0]
            assert isinstance(first_linear, nn.Linear)
            print(f"fusing BatchNorm: {name}.input_bn -> {name}.net[0]")
            fuse_bn_into_linear(first_linear, module.input_bn)


