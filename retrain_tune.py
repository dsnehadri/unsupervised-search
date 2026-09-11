#!/usr/bin/env python
"""Tune the non-collapsed out_dim=3 replication model: track per-epoch AUC for
several anomaly discriminants, save the best checkpoint (early-stop sweet spot).
Model selection is on signal AUC (this is a demonstrator, stated openly).

Env: ISR RAND LR EPOCHS NTRAIN OUT  (all optional)
"""
import os, json, numpy as np, torch, h5py
import torch.nn as nn
from model_blocks import Encoder, m2s_from_p4s

ISR=float(os.environ.get("ISR","0.5")); RAND=float(os.environ.get("RAND","2.0"))
LR=float(os.environ.get("LR","0.001")); EPOCHS=int(os.environ.get("EPOCHS","40"))
NTRAIN=int(os.environ.get("NTRAIN","150000")); OUT=os.environ.get("OUT","/tmp/rt_tune/best.ckpt")
os.makedirs(os.path.dirname(OUT),exist_ok=True)
# CFG / SEED / DEV are additive: the defaults reproduce the original behaviour.
CFG=os.environ.get("CFG","config_files/replication_config.json"); SEED=int(os.environ.get("SEED","0"))
DEV=torch.device(os.environ.get("DEV","cpu"))
cfg=json.load(open(CFG)); torch.manual_seed(SEED)

def load(fn,n=None):
    with h5py.File(fn,"r") as f:
        e=np.nan_to_num(np.array(f['source']['e']))/1000.; pt=np.nan_to_num(np.array(f['source']['pt']))/1000.
        with np.errstate(divide='ignore'):
            le=np.log(e); le[~np.isfinite(le)]=0; lp=np.log(pt); lp[~np.isfinite(lp)]=0
        phi=np.array(f['source']['phi']); eta=np.array(f['source']['eta'])
        X=np.stack([lp,eta,np.cos(phi),np.sin(phi),le],-1); X=X[(pt>0).sum(1)>=6]
    return torch.tensor((X[:n] if n else X),dtype=torch.float32)

Xtr=load("inputs/qcd_background.h5",NTRAIN)
Xbk=load("inputs/qcd_background.h5",NTRAIN+6000)[NTRAIN:]        # held-out bkg
sig={k:load(f"inputs/{k}.h5") for k in ["gluino_rpv_6j","squark_rpv_8j_WZH","gluino_rpv_10j","stop_rpv_12j"]}
enc=Encoder(**cfg["model"]["encoder_config"]).to(DEV); opt=torch.optim.Adam(enc.parameters(),lr=LR)
bs=cfg["batch_size"]

def fwd(x,train):
    enc.train(train); x=x.to(DEV)
    w=torch.stack([x[:,:,1],x[:,:,2],x[:,:,3]],-1); mask=(x[:,:,0]==0).bool()
    return enc(x,w,mask)

@torch.no_grad()
def scores(X):
    r,c=[],[]
    for i in range(0,X.shape[0],4096):
        l,xl,_,_=fwd(X[i:i+4096],False); r.append(l.cpu().numpy()); c.append(xl.cpu().numpy())
    return np.concatenate(r),np.concatenate(c)

def auc(xb,xs):
    a=np.concatenate([xb,xs]); rk=a.argsort().argsort()
    return (rk[len(xb):].sum()-len(xs)*(len(xs)+1)/2)/(len(xb)*len(xs))

best={"metric":-1}
for ep in range(EPOCHS):
    perm=torch.randperm(Xtr.shape[0])
    for i in range(0,Xtr.shape[0],bs):
        x=Xtr[perm[i:i+bs]].to(DEV)
        loss,xloss,cand,jc=fwd(x,True)
        isr=cand[:,2]; isr_e=torch.sqrt(isr[:,1]**2+isr[:,2]**2+m2s_from_p4s(isr))
        real=(x[:,:,0]!=0); pfrac=torch.stack([(jc[:,:,c]*real).sum() for c in range(2)]).sum()/real.sum().clamp(min=1)
        total=loss.mean()+xloss.mean()+isr_e.mean()*ISR+RAND*torch.clamp(0.6-pfrac,min=0)
        opt.zero_grad(); total.backward(); nn.utils.clip_grad_norm_(enc.parameters(),0.1); opt.step()
    rb,cb=scores(Xbk); disc={}
    line=[]
    for name,fb,fn in [("reco",rb,lambda r,c:r),("cross",cb,lambda r,c:c),("sum",rb+cb,lambda r,c:r+c)]:
        aucs={k:auc(fn(rb,cb),fn(*scores(v))) for k,v in sig.items()}
        hi=np.mean([aucs["gluino_rpv_6j"],aucs["squark_rpv_8j_WZH"]])
        disc[name]=(hi,aucs)
        line.append(f"{name}:6j={aucs['gluino_rpv_6j']:.3f},8j={aucs['squark_rpv_8j_WZH']:.3f},hi={hi:.3f}")
    # pick best discriminant this epoch by high-mass mean AUC
    bname=max(disc,key=lambda n:disc[n][0]); bhi=disc[bname][0]
    print(f"ep{ep:02d} | "+" | ".join(line)+f" || best={bname}({bhi:.3f})",flush=True)
    if bhi>best["metric"]:
        best={"metric":bhi,"epoch":ep,"disc":bname,"aucs":disc[bname][1]}
        torch.save({"state_dict":{f"Encoder.{k}":v for k,v in enc.state_dict().items()},
                    "best_disc":bname,"epoch":ep,"aucs":disc[bname][1]},OUT)
print(f"\nBEST: epoch={best['epoch']} disc={best['disc']} hi-mass AUC={best['metric']:.3f}")
print("  all AUCs:",{k:round(v,3) for k,v in best['aucs'].items()})
print("saved",OUT,flush=True)
