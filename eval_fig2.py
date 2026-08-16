#!/usr/bin/env python
"""Eval a retrained Encoder checkpoint: per-event reco loss for bkg vs signal, AUC."""
import os, json, numpy as np, torch, h5py
from model_blocks import Encoder, ms_from_p4s, m2s_from_p4s

CKPT=os.environ.get("CKPT","/tmp/rt_fix/finalWeights.ckpt")
UNITFIX=os.environ.get("UNITFIX","1")=="1"
cfg=json.load(open("config_files/replication_config.json"))
enc=Encoder(**cfg["model"]["encoder_config"])
sd=torch.load(CKPT,map_location="cpu",weights_only=False)["state_dict"]
enc.load_state_dict({k.replace("Encoder.",""):v for k,v in sd.items()}); enc.eval()

def load(fn,n=None):
    with h5py.File(fn,"r") as f:
        e=np.nan_to_num(np.array(f['source']['e'])); pt=np.nan_to_num(np.array(f['source']['pt']))
        if UNITFIX: e=e/1000.
        pt=pt/1000.
        with np.errstate(divide='ignore'):
            le=np.log(e); le[~np.isfinite(le)]=0; lp=np.log(pt); lp[~np.isfinite(lp)]=0
        phi=np.array(f['source']['phi']); eta=np.array(f['source']['eta'])
        X=np.stack([lp,eta,np.cos(phi),np.sin(phi),le],-1); X=X[(pt>0).sum(1)>=6]
    if n: X=X[:n]
    return torch.tensor(X,dtype=torch.float32)

@torch.no_grad()
def reco_loss(X):
    out=[]
    for i in range(0,X.shape[0],4096):
        x=X[i:i+4096]; w=torch.stack([x[:,:,1],x[:,:,2],x[:,:,3]],-1); mask=(x[:,:,0]==0).bool()
        loss,xloss,_,_=enc(x,w,mask); out.append(loss.numpy())
    return np.concatenate(out)

def auc(xb,xs):
    a=np.concatenate([xb,xs]); r=a.argsort().argsort()
    return (r[len(xb):].sum()-len(xs)*(len(xs)+1)/2)/(len(xb)*len(xs))

b=reco_loss(load("inputs/qcd_background.h5",8000))
for sig in ["gluino_rpv_6j","gluino_rpv_10j","stop_rpv_12j","squark_rpv_8j_2000","squark_rpv_8j_WZH_2000"]:
    s=reco_loss(load(f"inputs/{sig}.h5"))
    print(f"{sig:20s} bkg_med={np.median(b):.3f} sig_med={np.median(s):.3f} AUC={auc(b,s):.3f}")
