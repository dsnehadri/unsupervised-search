# Run the anomaly model on a sample — runbook

Model: RPV-SUSY multijet anomaly search (Badea & Montejo Berlingen, arXiv:2309.05728).
This is the PyTorch reference that the VCK190 FPGA build (repo `aie-unsupervised-search`)
was ported from.

## 1. What it runs on — the file format

**`.h5` files of Delphes/Pythia-simulated jet events.** Structure:

```
source/pt    (N_events, 12)   leading ≤12 jets, pT-descending, zero-padded, MeV
source/eta   (N_events, 12)
source/phi   (N_events, 12)
source/e      (N_events, 12)  energy, MeV
EventVars/normweight  (N_events,)   per-event MC weight
```

Ready-made samples live in `inputs/` (and `/home/snehadri/sim_software/output_h5s/`):
- `qcd_background.h5` — Standard-Model background (should score LOW / non-anomalous)
- `squark_rpv_8j.h5`, `stop_rpv_12j.h5`, `gluino_rpv_6j.h5`, `gluino_rpv_10j.h5` — RPV-SUSY signal (should score HIGH)

### If you only have a Delphes ROOT file (start one step earlier)
`sim_software/root_to_h5.py` converts ROOT → this `.h5` (applies event selection:
jet pT > 25 GeV, ≥ 6 jets, HT > 1 TeV; computes E; pads to 12; GeV→MeV):
```
python3 /home/snehadri/sim_software/root_to_h5.py -i <delphes.root> -o sample.h5 [-w <weight>]
```

## 2. Preprocessing — it's automatic, don't run it separately

`evaluate.py` internally calls `batcher.loadDataFromH5()`, which turns the `.h5` into the
model input tensor `X` of shape `(N_events, 12, 5)`. The 5 per-jet features are:

```
[ log(pT[GeV]), eta, cos(phi), sin(phi), log(E) ]      # + a ≥6-jet event cut
```

You do NOT preprocess by hand — just point `evaluate.py` at the raw `.h5`.

## 3. Run the model (software / PyTorch)

Run from the repo root, using the `unsupervised_search` conda env:

```bash
cd /home/snehadri/repos/unsupervised-search
/home/snehadri/miniconda3/envs/unsupervised_search/bin/python evaluate.py \
    -c config_files/replication_config.json \
    -i inputs/qcd_background.h5 \
    -w experiments/replication/training_2026.03.27.20.27.35/finalWeights.ckpt \
    -o evaluate/
```

**The config MUST match the weights' experiment folder:**
- `replication_config.json` ↔ `experiments/replication/.../finalWeights.ckpt`  (this is the FPGA-deployed model)
- `minimal_config.json`     ↔ `experiments/minimal/.../finalWeights.ckpt`
- `default_config.json`     ↔ `experiments/paper/.../finalWeights.ckpt`

Add `--gpu` to run on GPU. (First run is slow — torch import takes ~30–60 s.)

### Output
Writes `evaluate/<sample>_transformer_classifier.h5`. The anomaly discriminant is the
per-event jet score in `pred_ptetaphim_max`; the paper uses the mean of its last column:
```python
import h5py, numpy as np
f = h5py.File("evaluate/qcd_background_transformer_classifier.h5")
score = np.array(f["pred_ptetaphim_max"][:, :, -1].mean(-1))   # one number per event
```
Signal samples should peak at higher scores than `qcd_background`.

## 4. (Optional) Turn a sample into FPGA board input

Only needed to run on the VCK190, not for a software score.
```bash
# a) export the quantized stage-0 input + weights from a sample
cd /home/snehadri/repos/unsupervised-search
python3 export_phase3.py -w experiments/replication/training_2026.03.27.20.27.35/finalWeights.ckpt \
    -c config_files/replication_config.json -i inputs/<sample>.h5
#    -> stage0_input_raw.npy, stage0_padding_mask.npy (+ per-stage goldens & weights)

# b) pack into the host binary (12 jets×5 feats + 12 mask = 72 words/event, ap_fixed<16,5>)
cd /home/snehadri/repos/aie-unsupervised-search
python3 src/pl_stream/pack_input.py \
    --jets  /home/snehadri/repos/unsupervised-search/stage0_input_raw.npy \
    --mask  /home/snehadri/repos/unsupervised-search/stage0_padding_mask.npy \
    --output input.bin --n_events 10
```
The board host reads `input.bin`. (The per-attention-block `.txt` goldens used by the
isolated emulators are a further slice of the `export_phase3` per-stage `.npy` outputs.)
