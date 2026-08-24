#!/usr/bin/env python
"""Reproduce Figs 2 & 3 of arXiv:2309.05728 from model outputs (figdata.npz)."""
import os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, AutoMinorLocator
from matplotlib.lines import Line2D

IN  = os.environ.get("IN","figdata.npz")
PFX = os.environ.get("PFX","")
TAG = os.environ.get("TAG","")
d = np.load(IN)

# ---- paper decay-structure labels (Table I) and colours ----
SIG = [
    ("gluino_rpv_6j",          r"$XX^{1500}\to 2\times j(jj)$   [6j]",   "#1f77b4"),
    ("gluino_rpv_10j",         r"$XX^{1500}\to 2\times jj(jjj)$ [10j]",  "#ff7f0e"),
    ("stop_rpv_12j",           r"$XX^{1500}\to 2\times jjj(jjj)$[12j]",  "#2ca02c"),
    ("squark_rpv_8j_WZH_2000", r"$XX^{2000}\to 2\times jj(jj)$  [8j]",   "#d62728"),
    ("squark_rpv_8j_2000",     r"$XX^{2000}\to 2\times j(jjj)$  [8j]",   "#9467bd"),
]

def paper_axes(ax):
    ax.tick_params(which="major", length=9, width=1.2, direction="in",
                   right=True, top=True, labelsize=12, pad=7)
    ax.tick_params(which="minor", length=4, width=0.9, direction="in",
                   right=True, top=True)
    for s in ax.spines.values():
        s.set_linewidth(1.2)

def frac_hist(ax, vals, bins, color, label, lw=1.6, ls="-"):
    vals = vals[np.isfinite(vals)]
    w = np.ones_like(vals) / vals.size          # -> fraction of events per bin
    h, _ = np.histogram(vals, bins=bins, weights=w)
    ax.hist(bins[:-1], bins, weights=h, histtype="step",
            color=color, lw=lw, ls=ls, label=label)
    return h

# ============================ FIGURE 2 ============================
mbins = np.arange(0, 4000, 100)
lbins = np.arange(-7, 5.6, 0.4)

fig, (axm, axl) = plt.subplots(2, 1, figsize=(7.0, 9.6))

# --- top: average reconstructed mass ---
frac_hist(axm, d["qcd_background__mlast"], mbins, "black", "Background", lw=1.8)
for key, lab, col in SIG:
    frac_hist(axm, d[key+"__mlast"], mbins, col, lab)
axm.set_xlim(0, 3500); axm.set_ylim(0, None)
axm.set_xlabel(r"$m_\mathrm{avg}$  [GeV]", fontsize=15, labelpad=6, ha="right", x=1.0)
axm.set_ylabel("Fraction of Events / 100 GeV", fontsize=14, labelpad=6, ha="right", y=1.0)
axm.xaxis.set_major_locator(MultipleLocator(500)); axm.xaxis.set_minor_locator(AutoMinorLocator(5))
axm.yaxis.set_minor_locator(AutoMinorLocator(4))
paper_axes(axm)
axm.legend(frameon=False, fontsize=11, loc="upper right", handlelength=1.3, labelspacing=0.3)
axm.set_title(f"Fig. 2 (top) — average reconstructed mass{TAG}", fontsize=12, loc="left", pad=8)

# --- bottom: reconstruction loss ---
frac_hist(axl, np.log(d["qcd_background__loss"][d["qcd_background__loss"]>0]), lbins, "black", "Background", lw=1.8)
for key, lab, col in SIG:
    l = d[key+"__loss"]; l = np.log(l[l>0])
    frac_hist(axl, l, lbins, col, lab)
axl.set_xlim(-6.5, 5.0); axl.set_ylim(0, None)
axl.set_xlabel("Log(Loss)", fontsize=15, labelpad=6, ha="right", x=1.0)
axl.set_ylabel("Fraction of Events / 0.4", fontsize=14, labelpad=6, ha="right", y=1.0)
axl.xaxis.set_major_locator(MultipleLocator(2)); axl.xaxis.set_minor_locator(AutoMinorLocator(4))
axl.yaxis.set_minor_locator(AutoMinorLocator(4))
paper_axes(axl)
axl.text(0.015, 0.97, "low loss = background-like\nhigh loss = anomalous (signal)",
         transform=axl.transAxes, va="top", fontsize=10, color="#444444")
axl.set_title(f"Fig. 2 (bottom) — autoencoder reconstruction loss{TAG}", fontsize=12, loc="left", pad=8)

fig.tight_layout()
fig.savefig(f"fig2_reproduction{PFX}.png", dpi=200, bbox_inches="tight")
fig.savefig(f"fig2_reproduction{PFX}.pdf", bbox_inches="tight")
print("saved fig2_reproduction.png/pdf")

# ============================ FIGURE 3 ============================
def peak_fwhm(vals, bins):
    h, _ = np.histogram(vals[np.isfinite(vals)], bins=bins)
    pk = h.argmax()
    peak = 0.5*(bins[pk]+bins[pk+1]); half = h[pk]/2
    li = np.argmin(np.abs(h[:pk]-half)) if pk>0 else 0
    ri = np.argmin(np.abs(h[pk+1:]-half))+pk+1 if pk+1<len(h) else pk
    return peak, bins[ri]-bins[li]

fig3, ax = plt.subplots(figsize=(7.2, 5.6))
series = [
    ("qcd_background", "black", "Background"),
    ("stop_rpv_12j",   "#2ca02c", r"$\tilde t\tilde t\to 2\times jjj(jjj)$ [12j]"),
]
for key, col, base in series:
    for tag, ls, lab in [("__mlast","-","Last layer"),
                         ("__mfirst",":","First layer"),
                         ("__minasym","--","Min. Asym.")]:
        v = d[key+tag]
        pk, fwhm = peak_fwhm(v, mbins)
        frac_hist(ax, v, mbins, col, f"{base} — {lab} ({pk:.0f}, {fwhm:.0f})",
                  lw=1.7 if ls=="-" else 1.4, ls=ls)
ax.set_xlim(0, 3500); ax.set_ylim(0, None)
ax.set_xlabel(r"$m_\mathrm{avg}$  [GeV]", fontsize=15, labelpad=6, ha="right", x=1.0)
ax.set_ylabel("Fraction of Events / 100 GeV", fontsize=14, labelpad=6, ha="right", y=1.0)
ax.xaxis.set_major_locator(MultipleLocator(500)); ax.xaxis.set_minor_locator(AutoMinorLocator(5))
ax.yaxis.set_minor_locator(AutoMinorLocator(4))
paper_axes(ax)
ax.legend(frameon=False, fontsize=10.5, loc="upper right", handlelength=1.8, labelspacing=0.35,
          title="(peak, FWHM) [GeV]", title_fontsize=10)
ax.set_title(f"Fig. 3 — last vs first ABC layer vs min-mass-asymmetry{TAG}", fontsize=12, loc="left", pad=8)
fig3.tight_layout()
fig3.savefig(f"fig3_reproduction{PFX}.png", dpi=200, bbox_inches="tight")
fig3.savefig(f"fig3_reproduction{PFX}.pdf", bbox_inches="tight")
print("saved fig3_reproduction.png/pdf")
