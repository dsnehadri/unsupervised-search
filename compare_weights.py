# compare_weights.py
import torch
import sys

ckpt1 = torch.load(sys.argv[1], map_location="cpu")
ckpt2 = torch.load(sys.argv[2], map_location="cpu")

state1 = ckpt1["state_dict"]
state2 = ckpt2["state_dict"]

print(f"File 1 keys: {len(state1)}")
print(f"File 2 keys: {len(state2)}")

# Check if same keys
missing_in_2 = set(state1.keys()) - set(state2.keys())
missing_in_1 = set(state2.keys()) - set(state1.keys())
if missing_in_2:
    print(f"Keys in file 1 but not 2: {missing_in_2}")
if missing_in_1:
    print(f"Keys in file 2 but not 1: {missing_in_1}")

# Compare shared keys
shared = set(state1.keys()) & set(state2.keys())
for key in sorted(shared):
    w1 = state1[key].float()
    w2 = state2[key].float()
    if w1.shape != w2.shape:
        print(f"{key}: SHAPE MISMATCH {w1.shape} vs {w2.shape}")
        continue
    diff = (w1 - w2).abs()
    print(f"{key}: max_diff={diff.max().item():.6e}, mean_diff={diff.mean().item():.6e}, match={torch.allclose(w1, w2, atol=1e-5)}")