#!/usr/bin/env python
"""Compute quantities for reproducing Figs 2 & 3 of arXiv:2309.05728.

Runs the Passwd-ABC model (paper weights) on the provided input samples and
extracts, in consistent GeV units:
  - last-layer average candidate mass  (Fig 2 top, Fig 3 solid)
  - first-ABC-layer average candidate mass (Fig 3 dotted/first-layer)
  - autoencoder reconstruction loss -> log(loss) (Fig 2 bottom)
  - brute-force minimum-mass-asymmetry mass (Fig 3 dashed baseline)
Results cached to figdata.npz.
"""
import os, json, itertools
import numpy as np, torch, h5py

from model import StepLightning
from model_blocks import x_to_p4, ms_from_p4s
from batcher import loadDataFromH5

CFG = os.environ.get("CFG","config_files/2309.05728/optimal_T2.json")
W   = os.environ.get("W","config_files/2309.05728/finalWeights.ckpt")
OUT = os.environ.get("OUT","figdata.npz")
SAMPLES = {
    "qcd_background":    "inputs/qcd_background.h5",
    "gluino_rpv_6j":     "inputs/gluino_rpv_6j.h5",
    "gluino_rpv_10j":    "inputs/gluino_rpv_10j.h5",
    "stop_rpv_12j":      "inputs/stop_rpv_12j.h5",
    "squark_rpv_8j":     "inputs/squark_rpv_8j.h5",
    "squark_rpv_8j_WZH": "inputs/squark_rpv_8j_WZH.h5",
    "squark_rpv_8j_2000":     "inputs/squark_rpv_8j_2000.h5",
    "squark_rpv_8j_WZH_2000": "inputs/squark_rpv_8j_WZH_2000.h5",
}

cfg = json.load(open(CFG))
cfg["model"]["weights"] = W
model = StepLightning(**cfg["model"]).eval()
enc = model.Encoder
T = enc.T


@torch.no_grad()
def forward_capture(x):
    """Replicate Encoder.forward (eval mode) but capture jet_choice after the
    first obj/cand/cross block (ib==0) and at the end. Returns dict of arrays."""
    mask = (x[:, :, 0] == 0).bool()
    w = torch.stack([x[:, :, 1], x[:, :, 2], x[:, :, 3]], -1)
    originalx = x
    jp4 = x_to_p4(originalx)  # (N,12,4) consistent GeV

    xe = enc.embed(x)
    xe = xe.masked_fill(mask.unsqueeze(-1).repeat(1, 1, xe.shape[-1]).bool(), 0)

    first_choice = None
    c = None
    for ib in range(len(enc.obj_blocks)):
        if enc.doWij and ib == 0:
            wij = enc.mlp(_pairwise(w)).squeeze(-1)
            wij = wij.repeat_interleave(enc.obj_blocks[ib].attn.num_heads, dim=0)
        xe = enc.obj_blocks[ib](Q=xe, K=xe, V=xe, key_padding_mask=mask.bool(), attn_mask=wij)
        xe = xe.masked_fill(mask.unsqueeze(-1).repeat(1, 1, xe.shape[-1]).bool(), 0)
        jet_choice = enc.get_jet_choice(xe)
        c = torch.bmm(jet_choice.transpose(2, 1), xe)
        c = enc.cand_blocks[ib](Q=c, K=c, V=c, key_padding_mask=None, attn_mask=None)
        xe = enc.cross_blocks[ib](Q=xe, K=c, V=c, key_padding_mask=None, attn_mask=None)
        xe = xe.masked_fill(mask.unsqueeze(-1).repeat(1, 1, xe.shape[-1]).bool(), 0)
        if ib == 0:
            first_choice = jet_choice.detach()

    final_choice = enc.get_jet_choice(xe).detach()

    # candidate p4 & masses from ORIGINAL jets (GeV)
    def mavg(choice):
        cp4 = torch.bmm(choice.transpose(2, 1), jp4)       # (N,T,4)
        m = ms_from_p4s(cp4)                                # (N,T) GeV
        return m[:, :2].mean(-1)                            # average of two parents

    # autoencoder reco loss (same as model.forward), on final candidates
    cmass = ms_from_p4s(torch.bmm(final_choice.transpose(2, 1), jp4)) / enc.mass_scale
    cfeat = torch.cat([c[:, :, T:], cmass[:, :, None]], -1)
    c0, c1 = cfeat[:, 0], cfeat[:, 1]
    ae = lambda z: enc.ae_out(enc.ae_in(z))
    loss = ((c0 - ae(c0)) ** 2).mean(-1) + ((c1 - ae(c1)) ** 2).mean(-1)

    return (mavg(final_choice).numpy(), mavg(first_choice).numpy(), loss.numpy())


def _pairwise(w):
    from model_blocks import pairwise
    return pairwise(w)


def min_asym_mass(jp4, njet, max_events=None):
    """Brute-force minimum mass-asymmetry partition into two non-empty groups.
    jp4: (N,12,4) GeV, padded jets are zero. Returns mavg per event."""
    jp4 = np.asarray(jp4)
    N = jp4.shape[0]
    if max_events and N > max_events:
        idx = np.linspace(0, N - 1, max_events).astype(int)
        jp4 = jp4[idx]; njet = njet[idx]; N = max_events
    out = np.full(N, np.nan)
    # precompute partition masks per jet-count (fix jet0 in group A to avoid dup)
    maskcache = {}
    for n in np.unique(njet):
        n = int(n)
        if n < 2:
            continue
        combos = []
        for r in range(0, n):  # jets 1..n-1 freely assigned; jet0 fixed in A
            for extra in itertools.combinations(range(1, n), r):
                m = np.zeros(n, bool); m[0] = True
                for e in extra: m[e] = True
                combos.append(m)
        maskcache[n] = np.array(combos)  # (P, n)
    for n, masks in maskcache.items():
        sel = np.where(njet == n)[0]
        if len(sel) == 0:
            continue
        jets = jp4[sel][:, :n, :]                      # (E,n,4)
        # groupA sums: (E,P,4) = einsum over masks
        A = np.einsum('pn,enf->epf', masks.astype(float), jets)      # (E,P,4)
        B = jets.sum(1)[:, None, :] - A
        def m(p):
            m2 = p[..., 0] ** 2 - p[..., 1] ** 2 - p[..., 2] ** 2 - p[..., 3] ** 2
            return np.sqrt(np.clip(m2, 0, None))
        mA, mB = m(A), m(B)
        valid = (mA + mB) > 0
        asym = np.where(valid, np.abs(mA - mB) / (mA + mB + 1e-9), np.inf)
        best = asym.argmin(1)
        ei = np.arange(len(sel))
        out[sel] = 0.5 * (mA[ei, best] + mB[ei, best])
    return out


results = {}
for name, path in SAMPLES.items():
    x = loadDataFromH5(path)               # (N,12,5) fixed-units features
    jp4 = x_to_p4(x).numpy()               # GeV
    njet = (jp4[:, :, 0] > 0).sum(1)
    ml, mf, loss = [], [], []
    B = 20000
    for i in range(0, x.shape[0], B):
        a, b, l = forward_capture(x[i:i+B])
        ml.append(a); mf.append(b); loss.append(l)
    results[name+"__mlast"] = np.concatenate(ml)
    results[name+"__mfirst"] = np.concatenate(mf)
    results[name+"__loss"] = np.concatenate(loss)
    # min-asym only needed for compare plot (bkg + stop12j); subsample bkg
    if name in ("qcd_background", "stop_rpv_12j"):
        me = 30000 if name == "qcd_background" else None
        results[name+"__minasym"] = min_asym_mass(jp4, njet, max_events=me)
    print(f"{name:20s} N={x.shape[0]:6d} mlast_med={np.median(results[name+'__mlast']):6.0f} "
          f"mfirst_med={np.median(results[name+'__mfirst']):6.0f} "
          f"logloss_med={np.median(np.log(results[name+'__loss'][results[name+'__loss']>0])):+.2f}")

np.savez(OUT, **results)
print("saved "+OUT)
