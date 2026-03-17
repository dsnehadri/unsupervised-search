#!/usr/bin/env python
# plot_mass.py

# usage: 

import numpy as np
import h5py
import matplotlib.pyplot as plt
import argparse

# usage 
# python3 plot_mass.py -s /home/snehadri/repos/unsupervised-search/evaluate/replication_weights/gluino_rpv_6j_transformer_classifier.h5 -b /home/snehadri/repos/unsupervised-search/evaluate/replication_weights/qcd_background_transformer_classifier.h5 -o mass_plot_replication_weights.png
# python3 plot_mass.py -s /home/snehadri/repos/unsupervised-search/evaluate/paper_weights/gluino_rpv_6j_transformer_classifier.h5 -b /home/snehadri/repos/unsupervised-search/evaluate/paper_weights/qcd_background_transformer_classifier.h5 -o mass_plot_paper_weights.png

parser = argparse.ArgumentParser()
parser.add_argument("-s", "--signal", required=True, help="Signal h5 file")
parser.add_argument("-b", "--background", required=True, help="Background h5 file")
parser.add_argument("-o", "--output", default="mass_plot.png", help="Output plot file")
parser.add_argument("--label", default="signal", help="Signal legend label")
args = parser.parse_args()

s = h5py.File(args.signal, "r")
b = h5py.File(args.background, "r")

smavg = np.array(s["pred_ptetaphim_max"][:, :, -1].mean(-1)) / 1000.
bmavg = np.array(b["pred_ptetaphim_max"][:, :, -1].mean(-1)) / 1000

bins = np.linspace(0, 3500, 36)
plt.hist(bmavg, density=True, bins=bins, histtype="step", color="black", label="bkg")
plt.hist(smavg, density=True, bins=bins, histtype="step", color="blue", label=args.label)
plt.xlabel("Average Candidate Mass [GeV]")
plt.ylabel("Density")
plt.legend()
plt.savefig(args.output, dpi=150, bbox_inches="tight")
print(f"Saved to {args.output}")


# python -c "
# import h5py, numpy as np
# s = h5py.File('evaluate/paper_weights/gluino_rpv_6j_transformer_classifier.h5','r')
# b = h5py.File('evaluate/paper_weights/qcd_background_transformer_classifier.h5','r')
# smavg = np.array(s['pred_ptetaphim_max'][:,:,-1].mean(-1))
# bmavg = np.array(b['pred_ptetaphim_max'][:,:,-1].mean(-1))
# print('Signal: min={}, max={}, mean={}, std={}, shape={}'.format(smavg.min(), smavg.max(), smavg.mean(), smavg.std(), smavg.shape))
# print('Bkg: min={}, max={}, mean={}, std={}, shape={}'.format(bmavg.min(), bmavg.max(), bmavg.mean(), bmavg.std(), bmavg.shape))
# print('Signal nonzero:', np.count_nonzero(smavg))
# print('Bkg nonzero:', np.count_nonzero(bmavg))
# "