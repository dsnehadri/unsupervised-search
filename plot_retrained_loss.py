#!/usr/bin/env python
"""Software 'target' loss panel from the RETRAINED (non-collapsed) out_dim=3
replication model — what a rebuilt pl_stream fabric should reproduce."""
import os, json, numpy as np, torch, h5py, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from model_blocks import Encoder

CKPT=os.environ.get("CKPT","/tmp/rt_final/finalWeights.ckpt")
cfg=json.load(open("config_files/replication_config.json"))
enc=Encoder(**cfg["model"]["encoder_config"])
sd=torch.load(CKPT,map_location="cpu",weights_only=False)["state_dict"]
enc.load_state_dict({k.replace("Encoder.",""):v for k,v in sd.items()}); enc.eval()

def load(fn,n=None):
    with h5py.File(fn,"r") as f:
        e=np.nan_to_num(np.array(f['source']['e']))/1000.; pt=np.nan_to_num(np.array(f['source']['pt']))/1000.
        with np.errstate(divide='ignore'):
            le=np.log(e); le[~np.isfinite(le)]=0; lp=np.log(pt); lp[~np.isfinite(lp)]=0
        phi=np.array(f['source']['phi']); eta=np.array(f['source']['eta'])
        X=np.stack([lp,eta,np.cos(phi),np.sin(phi),le],-1); X=X[(pt>0).sum(1)>=6]
    return torch.tensor(X[:n] if n else X,dtype=torch.float32)

@torch.no_grad()
def reco(X):
    o=[]
    for i in range(0,X.shape[0],4096):
        x=X[i:i+4096]; w=torch.stack([x[:,:,1],x[:,:,2],x[:,:,3]],-1); mask=(x[:,:,0]==0).bool()
        l,_,_,_=enc(x,w,mask); o.append(l.numpy())
    return np.concatenate(o)

def auc(xb,xs):
    a=np.concatenate([xb,xs]); r=a.argsort().argsort()
    return (r[len(xb):].sum()-len(xs)*(len(xs)+1)/2)/(len(xb)*len(xs))

SIG=[("gluino_rpv_6j",r"$\tilde g\tilde g\to 2\times j(jj)$ [6j]","#1f77b4"),
     ("gluino_rpv_10j",r"$\tilde g\tilde g\to 2\times jj(jjj)$ [10j]","#ff7f0e"),
     ("stop_rpv_12j",r"$\tilde t\tilde t\to 2\times jjj(jjj)$ [12j]","#2ca02c"),
     ("squark_rpv_8j_WZH",r"$\tilde q\tilde q\to 2\times jj(jj)$ [8j]","#d62728")]
b=reco(load("inputs/qcd_background.h5",20000))
fig,ax=plt.subplots(figsize=(7.6,5.4))
bins=np.linspace(-4,6,50)
def H(v,c,lab,lw=1.8):
    lv=np.log(v[v>0]); ax.hist(lv,bins=bins,weights=np.ones_like(lv)/lv.size,histtype="step",color=c,lw=lw,label=lab)
H(b,"black","QCD background",2.0)
rows=[]
for key,lab,col in SIG:
    s=reco(load(f"inputs/{key}.h5")); a=auc(b,s); rows.append((lab,a))
    H(s,col,f"{lab}  (AUC {a:.2f})")
ax.tick_params(which="both",direction="in",right=True,top=True)
ax.xaxis.set_minor_locator(AutoMinorLocator(4)); ax.yaxis.set_minor_locator(AutoMinorLocator(4))
for sp in ax.spines.values(): sp.set_linewidth(1.2)
ax.set_xlabel("Log(reco loss)  — retrained non-collapsed model (software)",fontsize=12.5)
ax.set_ylabel("Fraction of events",fontsize=13); ax.legend(frameon=False,fontsize=10.5,loc="upper left")
ax.set_title("Fig 2 (bottom) TARGET — retrained out_dim=3 model separates signal/background\n"
             "(deployed FPGA weights give AUC~0.35; this is what a rebuild would reproduce)",fontsize=11,loc="left")
fig.tight_layout()
out="/home/snehadri/repos/aie-unsupervised-search/figs/fig2_loss_retrained_target.png"
fig.savefig(out,dpi=200,bbox_inches="tight"); fig.savefig(out.replace(".png",".pdf"),bbox_inches="tight")
print("saved",out)
print("bkg median log-loss=%.2f"%np.median(np.log(b[b>0])))
for lab,a in rows: print(f"  {lab:34s} AUC={a:.3f}")
