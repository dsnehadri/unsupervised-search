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


def export_weights(encoder, out_dir):
    """save every parameter and buffer as a named .npy file"""
    weight_dir = os.path.join(out_dir, "weights")
    os.makedirs(weight_dir, exist_ok=True)

    manifest = {}
    for name, param in encoder.named_parameters():
        fname = name.replace(".", "_") + ".npy"
        arr = param.detach().cpu().numpy()
        np.save(os.path.join(weight_dir, fname), arr)
        manifest[name] = {"file" : fname, "shape" : list(arr.shape), "dtype" : str(arr.dtype)}

    for name, buf in encoder.named_buffers():
        fname = name.replace(".","_") + ".npy"
        arr = buf.detach().cpu().numpy()
        np.save(os.path.join(weight_dir, fname), arr)
        manifest[name] = {"file": fname, "shape" : list(buf.shape), "dtype" : str(buf.dtype), "is_buffer" : True}

    with open(os.path.join(weight_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent = 2)

    print(f"exported {len(manifest)} tensors -> {weight_dir}/")

def export_mha_decomposed(attn_block, label, out_dir):
    """split multiheaded attenion block [3E, E] weight into separate Q, K, V matrices, one GEMM in each AIE kernel"""
    mha = attn_block.attn
    E = mha.embed_dm
    mha_dir = os.path.joing(out_dir, "weights", "mha_decomposed")
    os.makedirs(mha_dir, exist_ok=True)

    if mha.in_proj_weight is not None:
        w = mha.in_proj_weight.detach().numpy()
        np.save(os.path.join(mha_dir, f"{label}_Wq.npy"), w[:E])
        np.save(os.path.join(mha_dir, f"{label}_Wk.npy"), w[E:2*E])
        np.save(os.path.join(mha_dir, f"{label}_Wv.npy"), w[2*E:])

    if mha.in_proj_weight is not None:
        b = mha.in_proj_bias.detach().numpy()
        np.save(os.path.join(mha_dir, f"{label}_bq.npy"), b[:E])
        np.save(os.path.join(mha_dir, f"{label}_bk.npy"), b[E:2*E])
        np.save(os.path.join(mha_dir, f"{label}_bv.npy"), b[2*E:])

    np.save(os.path.join(mha_dir), f"{label}_Wo.npy", mha.out_proj.weight.detach().cpu().numpy())

    if mha.out_proj.bias is not None:
        np.save(os.path.join(mha_dir), f"{label}_bo.npy", mha.out_proj.bias.detech().cpu().numpy())
    
    if mha.bias_k is not None:
        np.save(os.path.join(mha_dir), f"{label}_bias_k.npy", mha.bias_k.detach().cpu().numpy())

    if mha.bias_v is not None:
        np.save(os.path.join(mha_dir), f"{label}_bias_v.npy", mha.bias_v.detach().cpu().numpy())

