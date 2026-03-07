#! /usr/bin/env python

'''
Author: Anthony Badea
'''

# python packages
import torch
import argparse
import numpy as np
import os
import h5py
import json
import glob
from tqdm import tqdm 
from model_blocks import x_to_p4
from matplotlib import pyplot as plt

# usage

# python evaluate_quantization.py     -c /home/snehadri/repos/unsupervised-search/config_files/default_config.json     -w /home/snehadri/repos/unsupervised-search/experiments/paper/training_2026.03.01.16.47.09/finalWeights.ckpt     -i /home/snehadri/repos/unsupervised-search/inputs/gluino_rpv_6j.h5     --bkg /home/snehadri/repos/unsupervised-search/inputs/qcd_background.h5     -o quantization_results     -b 1000

# multiprocessing
import torch.multiprocessing as mp
try:
    mp.set_start_method('spawn')
except RuntimeError:
    pass

# custom code
from batcher import loadDataFromH5
from model import StepLightning


BIT_CONFIGS = {
    "all_8bit":  {"embed": 8,  "mlp": 8,  "attn": 8,  "ae_encoder": 8,  "ae_decoder": 8,  "ae_latent": 8,  "candidate_bmm": 8},
    "latent_16": {"embed": 8,  "mlp": 8,  "attn": 8,  "ae_encoder": 8,  "ae_decoder": 8,  "ae_latent": 16, "candidate_bmm": 8},
    "embed_16":    {"embed": 16, "mlp": 8,  "attn": 8,  "ae_encoder": 8,  "ae_decoder": 8,  "ae_latent": 8,  "candidate_bmm": 8},
    "attn_16":     {"embed": 8,  "mlp": 8,  "attn": 16, "ae_encoder": 8,  "ae_decoder": 8,  "ae_latent": 8,  "candidate_bmm": 8},
    "mlp_16":      {"embed": 8,  "mlp": 16, "attn": 8,  "ae_encoder": 8,  "ae_decoder": 8,  "ae_latent": 8,  "candidate_bmm": 8},
    "all_16bit": {"embed": 16, "mlp": 16, "attn": 16, "ae_encoder": 16, "ae_decoder": 16, "ae_latent": 16, "candidate_bmm": 16},
}

def evaluate(model, x, device, batch_size):
    ''' perform the full model evaluation '''
    
    _loss, _xloss, _candidates_p4, _jet_choice = [], [], [], []
    niters = max(1, int(np.ceil(x.shape[0])/batch_size))
    print(f"  events: {x.shape[0]}, batch_size: {batch_size}, niters: {niters}")

    with torch.no_grad():

        for i in tqdm(range(niters)):
            start, end = i*batch_size, (i+1)*batch_size
            # be careful about the memory transfers to not use all gpu memory
            temp = x[start:end].to(device)
            loss, xloss, candidates_p4, jet_choice = model(temp)
            _loss.append(loss.cpu())
            _xloss.append(xloss.cpu())
            _candidates_p4.append(candidates_p4.cpu())
            _jet_choice.append(jet_choice.cpu())

        # concat
        loss = torch.concat(_loss)
        xloss = torch.concat(_xloss)
        jet_choice = torch.concat(_jet_choice)
        candidates_p4 = torch.concat(_candidates_p4)

        m2 = candidates_p4[:, :, 0]**2 - candidates_p4[:, :, 1]**2 - candidates_p4[:, :, 2]**2 - candidates_p4[:, :, 3]**2
        mass = torch.sqrt(torch.clamp(m2, 1e-4))
        mavg = (mass[:,0] + mass[:, 1]) / 2
        
        return {
            "loss" : loss,
            "loss_crossed" : xloss,
            "pred" : jet_choice, 
            "candidates_p4" : candidates_p4,
            "mavg": mavg,
        }
    
def calibrate(model, x, device, n_events = 2000, batch_size=500):
    n = min(n_events, x.shape[0])
    with torch.no_grad():
        for i in range(0, n, batch_size):
            _ = model(x[i:i+batch_size].to(device))
    print(f"    calibrated on {n} events")

def compare(baseline, quantized, label): 
    assign_base = baseline["pred"].argmax(dim=1)
    assign_quant = quantized["pred"].argmax(dim=1)
    flips = (assign_base != assign_quant).float()

    print(f"    {label}")
    print(f"    jet flip fraction: {flips.mean().item():.4f}")
    print(f"    events with flips: {(flips.sum(dim=-1) > 0).float().mean().item():.4f}")
    print(f"    loss mean diff: {(baseline['loss'] - quantized['loss']).abs().mean().item():.6f}")

def plot_results(all_results, sample_name, outdir):
    mass_bins = np.linspace(0, 3500, 36)
    loss_bins = np.linspace(4, 10, 51)
    fig, axes = plt.subplots(1, 2, figsize =(14,5))

    colors = {"float32": "black", "all_8bit": "red", "latent_16bit": "blue", "all_16bit": "green"}
    for config_name, res in all_results.items():
        color = colors.get(config_name, "gray")
        style = "-" if config_name == "float32" else "--"

        mavg = np.atleast_1d(res["mavg"].numpy()) / 1000.0 # MeV -> GeV
        axes[0].hist(mavg, bins = mass_bins, density = True, histtype = "step",
        color = color, linestyle = style, label = "config_name", linewidth = 1.5)

        log_loss = np.atleast_1d(torch.log10(res["loss"]).numpy())
        log_loss = log_loss[np.isfinite(log_loss)]
        axes[1].hist(log_loss, bins = loss_bins, density = True, histtype = "step",
                     color = color, linestyle = style, label = config_name, linewidth = 1.5)
        
    axes[0].set_xlabel("$m_{avg}$ [GeV]"); axes[0].set_ylabel("Density")
    axes[0].set_title(f"Reconstructed Mass - {sample_name}"); axes[0].set_ylabel("Density")
    axes[1].set_xlabel(f"Log(Loss)"); axes[1].set_ylabel("Density")
    axes[1].set_title(f"Anomaly Score - {sample_name}"); axes[1].legend(fontsize=8)

    plt.tight_layout()
    outpath = os.path.join(outdir, f"quantization_{sample_name}.png")
    plt.savefig(outpath, dpi=150); plt.close()
    print(f"Saved: {outpath}")

def options():
    parser = argparse.ArgumentParser(usage=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("-c", "--config_file", help="Configuration file.", default="./config_files/default_config.json")
    parser.add_argument("-i",  "--inFile", help="Data file to evaluate on.", default=None, required=True)
    parser.add_argument("--bkg", required=True, help="Background file")
    parser.add_argument("-o",  "--outDir", help="Directory to save evaluation output to.", default="./")
    parser.add_argument("-w",  "--weights", help="Pretrained weights to evaluate with.", default=None, required=True)
    parser.add_argument("-b", "--batch_size", help="Batch size", default=10**5, type=int)
    parser.add_argument('--gpu', action="store_true", help="Run evaluation on gpu.")
    return parser.parse_args()
 
if __name__ == "__main__":

    # user options
    ops = options()
    # understand device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if ops.gpu else "cpu"
    os.makedirs(ops.outDir, exist_ok=True)

    with open(ops.config_file) as f:
        model_config = json.load(f)
    model_config["model"]["weights"] = ops.weights

    x_sig = loadDataFromH5(ops.inFile)
    x_bkg = loadDataFromH5(ops.bkg)
    print(f"Signal: {x_sig.shape[0]} events")
    print(f"Background: {x_bkg.shape[0]} events")

    sig_name = os.path.basename(ops.inFile).split(".")[0]

    print("\n==== float32===")
    model = StepLightning(**model_config["model"])
    model.to(device); model.eval()
    base_sig = evaluate(model, x_sig, device, ops.batch_size)
    base_bkg = evaluate(model, x_bkg, device, ops.batch_size)

    all_sig = {"float32": base_sig}
    all_bkg = {"float32": base_bkg}

    for config_name, bit_config in BIT_CONFIGS.items():
        print(f"\n==== {config_name} ===")

        qmodel = StepLightning(**model_config["model"], quantize_config=bit_config)
        qmodel.to(device); qmodel.eval()

        print(" calibrating...")
        calibrate(qmodel, x_bkg, device)

        q_sig = evaluate(qmodel, x_sig, device, ops.batch_size)
        q_bkg = evaluate(qmodel, x_bkg, device, ops.batch_size)

        all_sig[config_name] = q_sig
        all_bkg[config_name] = q_bkg

        compare(base_sig, q_sig, sig_name)
        compare(base_bkg, q_bkg, "bkg")

    for name, res in all_sig.items():
        mavg = res["mavg"].numpy()
        print(f"{name}: mavg min = {np.nanmin(mavg):.1f}, max = {np.nanmax(mavg):.1f}, mean={np.nanmean(mavg):.1f}, nans = {np.isnan(mavg).sum()}")
        log_loss = res["loss"].numpy()
        print(f"{name}: log_loss     min = {np.nanmin(log_loss):.1f}, max = {np.nanmax(log_loss):.1f}, mean={np.nanmean(log_loss):.1f}, nans = {np.isnan(log_loss).sum()}")
        

    plot_results(all_sig, sig_name, ops.outDir)
    plot_results(all_bkg, "bkg", ops.outDir)
    print("\nDone!")