#!/usr/bin/env python
# plot_mass.py

# usage (multiple signals, in order):
# python3 plot_mass.py \
#   -s evaluate/replication_weights/gluino_rpv_6j_transformer_classifier.h5 \
#      evaluate/replication_weights/squark_rpv_8j_transformer_classifier.h5 \
#      evaluate/replication_weights/stop_rpv_12j_transformer_classifier.h5 \
#      evaluate/replication_weights/gluino_rpv_10j_transformer_classifier.h5 \
#   --label "Gluino RPV 6j" "Squark RPV 8j" "Stop RPV 12j" "Gluino RPV 10j" \
#   -b evaluate/replication_weights/qcd_background_transformer_classifier.h5 \
#   -o mass_plot_replication_weights.png

import numpy as np
import h5py
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.font_manager as fm
import seaborn as sns
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("-s", "--signal", nargs="+", required=True, help="One or more signal h5 files")
parser.add_argument("-b", "--background", required=True, help="Background h5 file")
parser.add_argument("-o", "--output", default="mass_plot.png", help="Output plot file")
parser.add_argument("--label", nargs="+", default=None, help="Signal legend labels (one per signal)")
parser.add_argument("--bkg-label", default="QCD background", help="Background legend label")
parser.add_argument("--title", default="Average Candidate Mass Distribution", help="Plot title")
args = parser.parse_args()

if args.label is None:
    args.label = [os.path.basename(p).replace("_transformer_classifier.h5", "") for p in args.signal]
assert len(args.label) == len(args.signal), "Number of --label entries must match --signal"

fm._load_fontmanager(try_read_cache=True)
font_family = "Montserrat"
available = {f.name for f in fm.fontManager.ttflist}
if font_family not in available:
    print(f"[warn] {font_family} not found in matplotlib fonts; falling back to default.")
    font_family = "DejaVu Sans"

def avg_mass(path):
    with h5py.File(path, "r") as f:
        return np.array(f["pred_ptetaphim_max"][:, :, -1].mean(-1)) / 1000.

bmavg = avg_mass(args.background)
sigs = [avg_mass(p) for p in args.signal]

sns.set_theme(
    context="talk",
    style="ticks",
    font=font_family,
    rc={
        "font.family": font_family,
        "axes.edgecolor": "#2b2b2b",
        "axes.linewidth": 1.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    },
)

bkg_color = "#222222"
sig_palette = sns.color_palette("Set1", n_colors=max(len(sigs), 3))
# When a single signal is plotted, use blue to match the paper overlay below.
if len(sigs) == 1:
    sig_palette = ["#1f77d4"] + list(sig_palette)[1:]

bins = np.linspace(0, 3500, 36)
centers = 0.5 * (bins[1:] + bins[:-1])
width = bins[1] - bins[0]

bkg_hist, _ = np.histogram(bmavg, bins=bins, density=True)

fig, ax = plt.subplots(figsize=(11, 7.5), dpi=150)

ax.bar(
    centers, bkg_hist, width=width,
    color=bkg_color, alpha=0.30, edgecolor="none",
    zorder=2,
)
ax.step(
    np.r_[bins[0], centers, bins[-1]],
    np.r_[bkg_hist[0], bkg_hist, bkg_hist[-1]],
    where="mid", color=bkg_color, linewidth=2.0, zorder=3,
    label=args.bkg_label,
)

for i, (mavg, lab) in enumerate(zip(sigs, args.label)):
    color = sig_palette[i]
    h, _ = np.histogram(mavg, bins=bins, density=True)
    ax.bar(
        centers, h, width=width,
        color=color, alpha=0.18, edgecolor="none",
        zorder=4 + 2 * i,
    )
    ax.step(
        np.r_[bins[0], centers, bins[-1]],
        np.r_[h[0], h, h[-1]],
        where="mid", color=color, linewidth=2.2,
        label=lab, zorder=5 + 2 * i,
    )

# Digitized from arXiv:2309.05728 Fig. (avg candidate mass), 35 bins of 100 GeV.
# Values are "Fraction of Events / 100 GeV"; divide by 100 to get probability density.
paper_bins = np.arange(0, 3600, 100)
paper_centers = 0.5 * (paper_bins[1:] + paper_bins[:-1])
paper_bkg_frac = np.array([
    0.000, 0.005, 0.040, 0.115, 0.175, 0.205, 0.205, 0.140, 0.085, 0.045,
    0.025, 0.015, 0.008, 0.005, 0.003, 0.002, 0.001, 0.001, 0.000, 0.000,
    0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000,
    0.000, 0.000, 0.000, 0.000, 0.000,
])
paper_sig6j_frac = np.array([
    0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000,
    0.010, 0.045, 0.072, 0.139, 0.155, 0.110, 0.080, 0.058, 0.044, 0.033,
    0.024, 0.017, 0.013, 0.010, 0.007, 0.005, 0.004, 0.003, 0.002, 0.001,
    0.001, 0.000, 0.000, 0.000, 0.000,
])
paper_bkg = paper_bkg_frac / 100.0  # density (1/GeV)
paper_sig = paper_sig6j_frac / 100.0

def weighted_mu_sigma(centers_arr, weights):
    w = weights / weights.sum()
    mu = float(np.sum(w * centers_arr))
    var = float(np.sum(w * (centers_arr - mu) ** 2))
    return mu, np.sqrt(var)

paper_bkg_mu, paper_bkg_sigma = weighted_mu_sigma(paper_centers, paper_bkg_frac)
paper_sig_mu, paper_sig_sigma = weighted_mu_sigma(paper_centers, paper_sig6j_frac)

paper_bkg_color = "#222222"
paper_sig_color = "#1f77d4"  # same blue as the live signal when N_sig == 1

ax.step(
    np.r_[paper_bins[0], paper_centers, paper_bins[-1]],
    np.r_[paper_bkg[0], paper_bkg, paper_bkg[-1]],
    where="mid", color=paper_bkg_color, linewidth=1.8, linestyle=(0, (5, 2)),
    label="Paper: Background", zorder=20,
)
ax.step(
    np.r_[paper_bins[0], paper_centers, paper_bins[-1]],
    np.r_[paper_sig[0], paper_sig, paper_sig[-1]],
    where="mid", color=paper_sig_color, linewidth=1.8, linestyle=(0, (5, 2)),
    label=r"Paper: $XX^{1500}\!\to\!2{\times}j(jj)$", zorder=21,
)

ax.set_xlim(bins[0], bins[-1])
ax.set_ylim(bottom=0)
ax.xaxis.set_major_locator(mticker.MultipleLocator(500))
ax.xaxis.set_minor_locator(mticker.MultipleLocator(100))
ax.tick_params(axis="both", which="major", length=6, width=1.1, direction="in")
ax.tick_params(axis="both", which="minor", length=3, width=0.8, direction="in")

ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
ax.yaxis.get_offset_text().set_fontsize(11)
ax.yaxis.get_offset_text().set_family(font_family)

ax.set_xlabel("Average Candidate Mass  [GeV]", fontsize=15, labelpad=10, family=font_family)
ax.set_ylabel("Normalized Density", fontsize=15, labelpad=10, family=font_family)
ax.set_title(args.title, fontsize=18, fontweight="bold", pad=15, loc="left", family=font_family)

rows = [("Sample", "μ [GeV]", "σ [GeV]", "N")]
for lab, mavg in zip(args.label, sigs):
    rows.append((lab, f"{mavg.mean():.1f}", f"{mavg.std():.1f}", f"{mavg.size:,}"))
rows.append((args.bkg_label, f"{bmavg.mean():.1f}", f"{bmavg.std():.1f}", f"{bmavg.size:,}"))
# Paper digitization: bin width 100 GeV → quote to nearest 10 GeV.
rows.append(("Paper: XX¹⁵⁰⁰→2×j(jj)", f"{round(paper_sig_mu, -1):.0f}", f"{round(paper_sig_sigma, -1):.0f}", "10,000"))
rows.append(("Paper: Background",      f"{round(paper_bkg_mu, -1):.0f}", f"{round(paper_bkg_sigma, -1):.0f}", "20,000"))

widths = [max(len(str(r[i])) for r in rows) for i in range(4)]
def fmt_row(r):
    return f"{r[0]:<{widths[0]}}  {r[1]:>{widths[1]}}  {r[2]:>{widths[2]}}  {r[3]:>{widths[3]}}"
stats_text = "\n".join(fmt_row(r) for r in rows)
stats_text = (
    fmt_row(rows[0]) + "\n"
    + "─" * (sum(widths) + 6) + "\n"
    + "\n".join(fmt_row(r) for r in rows[1:])
)

ax.text(
    0.985, 0.975, stats_text, transform=ax.transAxes,
    fontsize=9.5, va="top", ha="right",
    bbox=dict(boxstyle="round,pad=0.6", facecolor="white",
              edgecolor="#cccccc", linewidth=1.0, alpha=0.95),
    family="monospace", zorder=10,
)

legend = ax.legend(
    loc="upper right", bbox_to_anchor=(0.985, 0.62),
    frameon=True, framealpha=0.95, edgecolor="#cccccc",
    fontsize=10, title="Sample", title_fontsize=11,
)
legend.get_frame().set_linewidth(1.0)
plt.setp(legend.get_title(), family=font_family, fontweight="semibold")
for t in legend.get_texts():
    t.set_family(font_family)

sns.despine(ax=ax, top=True, right=True)
fig.tight_layout()
fig.savefig(args.output, dpi=200, bbox_inches="tight", facecolor="white")
print(f"Saved to {args.output}")
