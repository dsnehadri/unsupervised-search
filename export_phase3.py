import os
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
import yaml

#usage : python3 export_phase3.py -w /home/snehadri/repos/unsupervised-search/experiments/replication/training_2026.03.27.20.27.35/finalWeights.ckpt -c /home/snehadri/repos/unsupervised-search/config_files/replication_config.json -i /home/snehadri/repos/unsupervised-search/inputs/gluino_rpv_6j.h5

from batcher import loadDataFromH5
from model import StepLightning
from model_blocks import (Encoder, DNN_block, AttnBlock,
                          pairwise, x_to_p4, ms_from_p4s, get_mse)

def quantize_to_fixed(arr, W = 16, I = 5):
    # """simulate ap_fixed<W, I> truncation"""
    # F = W - I
    # scale = 2.0**F
    # return np.floor(arr * scale) / scale # floor to match HLS truncation
    return arr # no-op for HLS validation

# turns the batch normalization, which is just a constant at inference time, into a single linear operation
def fuse_bn_into_linear(linear, bn):
    """x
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

        
        if linear.bias is not None:
            linear.bias.data = linear.bias.data + linear.weight.data @ bn_bias
        else:
            linear.bias = nn.Parameter(linear.weight.data @ bn_bias)

        linear.weight.data = linear.weight.data * inv_std.unsqueeze(0)

    bn.weight.data.fill_(1.00)
    bn.bias.data.fill_(0)
    bn.running_mean.fill_(0)
    bn.running_var.fill_(1.0)
    bn.eps = 0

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
    E = mha.embed_dim
    mha_dir = os.path.join(out_dir, "weights", "mha_decomposed")
    os.makedirs(mha_dir, exist_ok=True)

    if mha.in_proj_weight is not None:
        w = mha.in_proj_weight.detach().cpu().numpy()
        np.save(os.path.join(mha_dir, f"{label}_Wq.npy"), w[:E])
        np.save(os.path.join(mha_dir, f"{label}_Wk.npy"), w[E:2*E])
        np.save(os.path.join(mha_dir, f"{label}_Wv.npy"), w[2*E:])

    if mha.in_proj_weight is not None:
        b = mha.in_proj_bias.detach().cpu().numpy()
        np.save(os.path.join(mha_dir, f"{label}_bq.npy"), b[:E])
        np.save(os.path.join(mha_dir, f"{label}_bk.npy"), b[E:2*E])
        np.save(os.path.join(mha_dir, f"{label}_bv.npy"), b[2*E:])

    np.save(os.path.join(mha_dir, f"{label}_Wo.npy"), mha.out_proj.weight.detach().cpu().numpy())

    if mha.out_proj.bias is not None:
        np.save(os.path.join(mha_dir, f"{label}_bo.npy"), mha.out_proj.bias.detach().cpu().numpy())
    
    if mha.bias_k is not None:
        np.save(os.path.join(mha_dir, f"{label}_bias_k.npy"), mha.bias_k.detach().cpu().numpy())

    if mha.bias_v is not None:
        np.save(os.path.join(mha_dir, f"{label}_bias_v.npy"), mha.bias_v.detach().cpu().numpy())

def instrumented_forward(encoder, x_batch):
    """run encoder, capture intermediate tensors between kernels"""

    vecs = {}

    def save(t, name):
        vecs[name] = t.detach().clone().cpu().numpy()

    def quant(t):
        return quantize_to_fixed(t)

    encoder.eval()
    with torch.no_grad():
        originalx = x_batch
        save(originalx, "stage0_input_raw")

        w = torch.stack([x_batch[:,:,1], x_batch[:,:,2], x_batch[:,:,3]], -1)
        mask = (x_batch[:,:,0] == 0).bool()
        save(mask, "stage0_padding_mask")

        # stage 1 encoding

        x = encoder.embed(x_batch)
        x = x.masked_fill(mask.unsqueeze(-1).repeat(1, 1, x.shape[-1]).bool(), 0)
        x = quant(x)
        save(x, "stage1_post_embedding")

        # stage 2 pairwise Wij

        wij_expanded = None
        if encoder.doWij:
            wij_raw = pairwise(w)
            save(wij_raw, "stage2_pairwise_raw")
            wij = encoder.mlp(wij_raw).squeeze(-1)
            wij = quant(wij)
            save(wij, "stage2_wij_post_mlp")
            # batch-major expansion (see model_blocks.py fix): repeat() scrambled
            # wij across events in batched exports, corrupting the golden tensors
            wij_expanded = wij.repeat_interleave(encoder.obj_blocks[0].attn.num_heads, dim=0)

        # stage 3 abc layers

        for ib in range(len(encoder.obj_blocks)):
            tag = f"stage3_layer{ib}"

            # object self-attention
            blk = encoder.obj_blocks[ib]
            residual = x.clone()
            attn_out, _ = blk.attn(query = x, key = x, value = x, key_padding_mask = mask.bool(),
                                   attn_mask = wij_expanded if ib == 0 else None)
            if attn_out.shape == residual.shape:
                attn_out = attn_out + residual
            attn_out = blk.post_attn_norm(attn_out)
            attn_out = quant(attn_out)
            save(attn_out, f"{tag}_post_attn_pre_ffn")

            ffn_out = blk.ffwd(attn_out)
            x = ffn_out + attn_out
            x = blk.post_ffwd_norm(x)
            x = x.masked_fill(mask.unsqueeze(-1).repeat(1, 1, x.shape[-1]).bool(), 0)
            x = quant(x)
            save(x, f"{tag}_post_obj_selfattn")

            # candidate building
            jet_choice = encoder.get_jet_choice(x)
            save(jet_choice, f"{tag}_jet_choice")
            c = torch.bmm(jet_choice.transpose(2,1), x)
            c = quant(c)
            save(c, f"{tag}_candidates_embedded")

            # candidate self attn
            c = encoder.cand_blocks[ib](Q = c, K = c, V = c, key_padding_mask=None,
                                        attn_mask = None)
            c = quant(c)
            save(c, f"{tag}_post_cand_selfattn")

            # cross attention
            x = encoder.cross_blocks[ib](Q = x, K = c, V = c, key_padding_mask = None,
                                         attn_mask =None)
            x = x.masked_fill(mask.unsqueeze(-1).repeat(1, 1, x.shape[-1]).bool(), 0)
            x = quant(x)
            save(x, f"{tag}_post_cross_attn")

        #stage 4 final candidate building

        jp4 = x_to_p4(originalx)
        save(jp4, "stage4_jet_p4")

        jet_choice = encoder.get_jet_choice(x)
        jet_choice = quant(jet_choice)
        save(jet_choice, "stage4_final_jet_choice")

        candidates_p4 = torch.bmm(jet_choice.transpose(2,1), jp4)
        save(candidates_p4, "stage4_candidates_p4")

        cmass = ms_from_p4s(candidates_p4) / encoder.mass_scale
        save(cmass, "stage4_candidate_mass_scale")

        c_ae = torch.cat([c[:, :, encoder.T:], cmass[:,:,None]], -1)
        c_ae = quant(c_ae)
        save(c_ae, "stage4_ae_input_features")

        # stage 5 autoencoder

        c0, c1 = c_ae[:,0], c_ae[:,1]
        save(c0, "stage5_ae_in_cand0")
        save(c1, "stage5_ae_in_cand1")

        c0_latent = encoder.ae_in(c0)
        c0_latent = quant(c0_latent)
        c1_latent = encoder.ae_in(c1)
        c1_latent = quant(c1_latent)
        save(c0_latent, "stage5_latent_cand0")
        save(c1_latent, "stage5_latent_cand1")

        c0_out = encoder.ae_out(c0_latent)
        c1_out = encoder.ae_out(c1_latent)
        save(c0_out, "stage5_ae_decoded_cand0")
        save(c1_out, "stage5_ae_decoded_cand1")

        # stage 6 loss / anomaly score

        loss = get_mse(c0, c0_out) + get_mse(c1, c1_out)
        xloss = get_mse(c0, c1_out) + get_mse(c1, c0_out)
        save(loss, "stage6_mse_loss")
        save(xloss, "stage6_mse_crossed_loss")

        latent_dist = torch.sum((c0_latent - c1_latent)**2, dim=-1)
        save(latent_dist, "stage6_latent_distance_l2sq")

    return vecs

def save_test_vectors(vectors, out_dir):
    tv_dir = os.path.join(out_dir, "test_vectors")
    os.makedirs(tv_dir, exist_ok=True)

    manifest = {}
    for name, arr in sorted(vectors.items()):
        fname = f"{name}.npy"
        np.save(os.path.join(tv_dir, fname), arr)
        manifest[name] = {"file" : fname, "shape" : list(arr.shape), "dtype" : str(arr.dtype)}

    with open(os.path.join(tv_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent = 2)

    print(f"\n test vector summary: ({len(manifest)} files -> {tv_dir}/)")
    print(f" {'Name':<45s} {'Shape'}")
    print("  " + "-" * 65)
    for name, info in sorted(manifest.items()):
        print(f"   {name:<45s} {info['shape']}")

# value range stats, for ap_fixed<W, I> sizing in HLS kernels

def export_value_ranges(vectors, weights_dir, out_dir):
    """record min/max/absmax for every weight and activation tensor"""

    ranges = {}

    # activations

    for name, arr in vectors.items():
        if arr.dtype == np.bool_:
            continue
        ranges[f"activation/{name}"] = {
            "min" : float(arr.min()),
            "max" : float(arr.max()),
            "absmax" : float(np.abs(arr).max()),
            "mean" : float(arr.mean()),
            "std" : float(arr.std())
        }

    # weights

    manifest_path = os.path.join(weights_dir, "manifest.json")
    if os.path.isfile(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        for param_name, info in manifest.items():
            arr = np.load(os.path.join(weights_dir, info["file"]))
            ranges[f"weight/{param_name}"] = {
                "min" : float(arr.min()),
                "max" : float(arr.max()),
                "absmax" : float(np.abs(arr).max()),
                "mean" : float(arr.mean()),
                "std" : float(arr.std())
            }


    with open(os.path.join(out_dir, "value_ranges.json"), "w") as f:
        json.dump(ranges, f, indent = 2)

    print(f"\n Value ranges for {len(ranges)} tensors -> value_ranges.json")
    print("(use absmax to size the integer bits in yoru ap_fixed declarations)")


def options():
    parser = argparse.ArgumentParser(
        description= "phase 3: export weights & test vectors for vck190",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("-w", "--weights", required=True, help="path to trained checkpoint (.ckpt)")
    parser.add_argument("-c", "--config_file", required = True, help="Model config (JSON or YAML)")
    parser.add_argument("-i", "--inFile", required=True, help="Input .h5 data file for test vectors")
    parser.add_argument("-o", "--outDir", default="./phase3_export", help="Output directory")
    parser.add_argument("--num_events", type=int, default=200, help="Number of events for test vectors")

    return parser.parse_args()

def main():
    args = options()
    os.makedirs(args.outDir, exist_ok=True)

    # load config
    print(f"config: {args.config_file}")
    with open(args.config_file, "r") as fp:
        if args.config_file.endswith((".yaml", ".yml")):
            model_config = yaml.load(fp, Loader=yaml.Loader)
            if "encoder_config" in model_config:
                model_config = {"model" : model_config}
        else:
            model_config = json.load(fp)

    # load model

    print("loading model...")
    model = StepLightning(**model_config["model"])

    print("loading checkpoint: {args.weights}")
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    model.eval()
    encoder = model.Encoder
    encoder.eval()

    # step 1 fuse batchnorm
    print("\n[1] fusing batchnorm into linear layers")
    fuse_all_batchnorms(encoder)

    # step 2 export fp32 weights
    print("\n[2] exporting weights...")
    export_weights(encoder, args.outDir)

    # decompose mha into q/k/v
    print("decomposing multiheaded attention -> q/k/v projections...")
    for ib in range(len(encoder.obj_blocks)):
        export_mha_decomposed(encoder.obj_blocks[ib], f"obj_blocks_{ib}", args.outDir)
        export_mha_decomposed(encoder.cand_blocks[ib], f"cand_blocks_{ib}", args.outDir)
        export_mha_decomposed(encoder.cross_blocks[ib], f"cross_blocks_{ib}", args.outDir)

    # step 3 load data and generate test vectors

    print(f"\n [3] loading {args.num_events} events from {args.inFile}...")
    X = loadDataFromH5(args.inFile)
    X = X[:args.num_events]
    print(f" Shape: {X.shape}")

    print("\n[4] running instrumented forward pass...")
    vectors = instrumented_forward(encoder, X)

    print("\n [5] Saving test vectors...")
    save_test_vectors(vectors, args.outDir)

    # step 4 value ranges for ap_fixed_sizing
    print("\n [6] computing value ranges for hls fixed-point sizing...")
    export_value_ranges(vectors, os.path.join(args.outDir, "weights"), args.outDir)

    # done

    print(f"\n{'='*60}")
    print(f"Phase 3 export complete -> {args.outDir}/")
    print(f"weights/                -- FP32 .npy per parameter")
    print(f"weights/mha_decomposed/ -- Q/K/V projection matrices")
    print(f"test vectors            -- per-stage boundary tensors")
    print(f"value_ranges.json       -- min/max/absmax for ap_fixed sizing")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
