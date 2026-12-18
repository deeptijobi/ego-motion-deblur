"""
Make the shareable weight files: copy runs/<run>/best.pt without the optimizer and
GradScaler state (only what train.load_run needs: model, cfg, name, it, best, run).

  python tools/export_weights.py <src_runs_dir> <dst_runs_dir> [run ...]
"""
import os
import sys

import torch

src, dst, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
runs = runs or sorted(d for d in os.listdir(src) if os.path.exists(os.path.join(src, d, "best.pt")))
for run in runs:
    ck = torch.load(os.path.join(src, run, "best.pt"), map_location="cpu", weights_only=False)
    keep = {k: ck[k] for k in ("model", "cfg", "name", "it", "best", "run") if k in ck}
    os.makedirs(os.path.join(dst, run), exist_ok=True)
    torch.save(keep, os.path.join(dst, run, "best.pt"))
    print(f"{run:22s} {ck['name']:14s} it {ck['it']:6d}  val {ck['best']:.2f} dB  "
          f"{os.path.getsize(os.path.join(dst, run, 'best.pt')) / 2**20:6.1f} MB")
