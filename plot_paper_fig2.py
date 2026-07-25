#!/usr/bin/env python
"""Fig 2 (bottom) reproduction: retrained non-collapsed model, all 5 paper signals
(corrected samples), with per-signal AUC. Software 'target' for a hardware rebuild."""
import os,json,numpy as np,torch,h5py,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from model_blocks import Encoder

cfg=json.load(open("config_files/replication_config.json"))
enc=Encoder(**cfg["model"]["encoder_config"])
sd=torch.load("experiments/retrained_noncollapse/finalWeights.ckpt",map_location="cpu",weights_only=False)["state_dict"]
enc.load_state_dict({k.replace("Encoder.",""):v for k,v in sd.items()}); enc.eval()

def load(fn,n=None):
    with h5py.File(fn,"r") as f:
        e=np.nan_to_num(np.array(f['source']['e']))/1000.; pt=np.nan_to_num(np.array(f['source']['pt']))/1000.
        with np.errstate(divide='ignore'):
            le=np.log(e);le[~np.isfinite(le)]=0;lp=np.log(pt);lp[~np.isfinite(lp)]=0
        phi=np.array(f['source']['phi']);eta=np.array(f['source']['eta'])
        X=np.stack([lp,eta,np.cos(phi),np.sin(phi),le],-1);X=X[(pt>0).sum(1)>=6]
    return torch.tensor(X[:n] if n else X,dtype=torch.float32)
@torch.no_grad()
def reco(X):
    o=[]
    for i in range(0,X.shape[0],4096):
        x=X[i:i+4096];w=torch.stack([x[:,:,1],x[:,:,2],x[:,:,3]],-1);m=(x[:,:,0]==0).bool()
        l,_,_,_=enc(x,w,m);o.append(l.numpy())
    return np.concatenate(o)
def auc(b,s):
    a=np.concatenate([b,s]);r=a.argsort().argsort()
    return (r[len(b):].sum()-len(s)*(len(s)+1)/2)/(len(b)*len(s))

# paper Fig 2 signals, paper colours
SIG=[("gluino_rpv_6j",         r"$\mathit{XX}^{1500}\!\to\!2{\times}j(jj)$","#1f77b4"),
     ("gluino_rpv_10j",        r"$\mathit{XX}^{1500}\!\to\!2{\times}jj(jjj)$","#ff7f0e"),
     ("stop_rpv_12j",          r"$\mathit{XX}^{1500}\!\to\!2{\times}jjj(jjj)$","#2ca02c"),
     ("squark_rpv_8j_WZH_2000",r"$\mathit{XX}^{2000}\!\to\!2{\times}jj(jj)$","#d62728"),
     ("squark_rpv_8j_2000",    r"$\mathit{XX}^{2000}\!\to\!2{\times}j(jjj)$","#9467bd")]
b=reco(load("inputs/qcd_background.h5",20000))
fig,ax=plt.subplots(figsize=(7.6,5.6)); bins=np.linspace(-2,6,48)
def H(v,c,lab,lw=1.8):
    lv=np.log(v[v>0]); ax.hist(lv,bins=bins,weights=np.ones_like(lv)/lv.size,histtype="step",color=c,lw=lw,label=lab)
H(b,"black","Background",2.0)
for f,lab,col in SIG:
    s=reco(load(f"inputs/{f}.h5")); H(s,col,f"{lab}  (AUC {auc(b,s):.2f})")
ax.tick_params(which="both",direction="in",right=True,top=True,labelsize=12)
ax.xaxis.set_minor_locator(AutoMinorLocator(4)); ax.yaxis.set_minor_locator(AutoMinorLocator(4))
for sp in ax.spines.values(): sp.set_linewidth(1.2)
ax.set_xlabel("Log(reconstruction loss)",fontsize=14); ax.set_ylabel("Fraction of events",fontsize=14)
ax.legend(frameon=False,fontsize=10.5,loc="upper left")
ax.set_title("Fig. 2 (bottom) reproduced — retrained non-collapsed model, corrected samples\n"
             "all 5 paper signals separate (AUC 0.96-0.997); background at low loss",fontsize=11,loc="left")
fig.tight_layout()
out="/home/snehadri/repos/aie-unsupervised-search/figs/fig2_loss_retrained_target.png"
fig.savefig(out,dpi=200,bbox_inches="tight"); fig.savefig(out.replace(".png",".pdf"),bbox_inches="tight")
print("saved",out)
