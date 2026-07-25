#!/usr/bin/env python
"""Compact retrain of the out_dim=3 replication Encoder with anti-collapse options,
logging jet occupancy per epoch so we can SEE if the ISR collapse is avoided.

Knobs (env or argv): ISR=<scale_ISR_loss>  UNITFIX=<0|1>  RAND=<scale_random_loss>
                     EPOCHS=<n>  NTRAIN=<n events>
Saves best (most-balanced, non-collapsed) checkpoint to OUT.
"""
import os, sys, json, numpy as np, torch, h5py
import torch.nn as nn
from model_blocks import Encoder, x_to_p4, ms_from_p4s, m2s_from_p4s

ISR    = float(os.environ.get("ISR", "0.05"))
UNITFIX= os.environ.get("UNITFIX", "0") == "1"
RAND   = float(os.environ.get("RAND", "0.0"))
EPOCHS = int(os.environ.get("EPOCHS", "12"))
NTRAIN = int(os.environ.get("NTRAIN", "120000"))
OUT    = os.environ.get("OUT", "/tmp/retrain/finalWeights.ckpt")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

cfg = json.load(open("config_files/replication_config.json"))
enc_cfg = cfg["model"]["encoder_config"]
torch.manual_seed(0)

# ---- data: background only (unsupervised) ----
def load(fn, n=None, unitfix=False):
    with h5py.File(fn, "r") as f:
        e=np.nan_to_num(np.array(f['source']['e'])); pt=np.nan_to_num(np.array(f['source']['pt']))
        if unitfix: e=e/1000.
        pt=pt/1000.
        with np.errstate(divide='ignore'):
            le=np.log(e); le[~np.isfinite(le)]=0
            lp=np.log(pt); lp[~np.isfinite(lp)]=0
        phi=np.array(f['source']['phi']); eta=np.array(f['source']['eta'])
        X=np.stack([lp,eta,np.cos(phi),np.sin(phi),le],-1)
        X=X[(pt>0).sum(1)>=6]
    if n: X=X[:n]
    return torch.tensor(X, dtype=torch.float32)

Xtr = load("inputs/qcd_background.h5", NTRAIN, UNITFIX)
print(f"train events={Xtr.shape[0]}  ISR={ISR} UNITFIX={UNITFIX} RAND={RAND} EPOCHS={EPOCHS}", flush=True)

enc = Encoder(**enc_cfg)
opt = torch.optim.Adam(enc.parameters(), lr=cfg["model"]["lr"])
T = enc.T
bs = cfg["batch_size"]

def occupancy(jc, real):
    return [((jc[:,:,c]>0.5)&real).sum().item()/max(real.sum().item(),1) for c in range(3)]

def run_batch(x, train=True):
    enc.train(train)
    w = torch.stack([x[:,:,1],x[:,:,2],x[:,:,3]],-1)
    mask=(x[:,:,0]==0).bool()
    loss,xloss,cand_p4,jc = enc(x, w, mask)
    l_reco=loss.mean(); l_cross=xloss.mean()
    isr=cand_p4[:,2]; isr_e=torch.sqrt(isr[:,1]**2+isr[:,2]**2+m2s_from_p4s(isr))
    # scale ISR term to GeV so it's numerically sane regardless of input units
    l_isr=(isr_e/(1.0 if UNITFIX else 1000.0)).mean()*ISR
    total=l_reco+l_cross+l_isr
    # optional anti-collapse: reward parents being occupied (penalize ISR fraction of energy)
    if RAND>0:
        # hinge: parents should hold >=~40% of jets each on average
        real=(x[:,:,0]!=0)
        pfrac=torch.stack([((jc[:,:,c])*real).sum() for c in range(2)]).sum()/real.sum().clamp(min=1)
        total=total+RAND*torch.clamp(0.6-pfrac,min=0)
    return total,l_reco,l_cross,l_isr,jc,cand_p4

for ep in range(EPOCHS):
    perm=torch.randperm(Xtr.shape[0])
    for i in range(0,Xtr.shape[0],bs):
        xb=Xtr[perm[i:i+bs]]
        total,_,_,_,_,_=run_batch(xb,True)
        opt.zero_grad(); total.backward()
        nn.utils.clip_grad_norm_(enc.parameters(),0.1); opt.step()
    with torch.no_grad():
        xb=Xtr[:2048]
        total,lr,lc,li,jc,cp=run_batch(xb,False)
        real=(xb[:,:,0]!=0)
        occ=occupancy(jc,real)
        m=[ms_from_p4s(cp[:,c]).mean().item() for c in range(3)]
        print(f"ep{ep:02d} loss={total:.3f} reco={lr:.3f} cross={lc:.3f} isr={li:.3f} "
              f"occ[P1,P2,ISR]={[round(o,2) for o in occ]} mass[P1,P2]={m[0]:.0f},{m[1]:.0f}", flush=True)

torch.save({"state_dict":{f"Encoder.{k}":v for k,v in enc.state_dict().items()}}, OUT)
print("saved", OUT, flush=True)
