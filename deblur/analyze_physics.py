"""
Final-report "why" experiments (test split, inference only):

  --rl-robust   Richardson-Lucy (10 it., no learning) with the same perturbed metadata as
                evaluate_robust.py. If RL shows the same asymmetry as ours (over-estimated
                motion hurts much more than under-estimated), the fragility comes from the
                physics of deconvolution, not from the network.
  --op-n        ours evaluated with a different number of sub-exposures N in the operator at
                test time (trained with N = 8; the data were synthesized with N = 64 along the
                true trajectory): how much does the operator's discretization matter?

Writes outputs/final/rl_robust.csv, op_n.csv.
  python analyze_physics.py --rl-robust --op-n 4 8 16 32 --run ours
"""
import argparse
import csv
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate_robust import perturb, psnr8
from model import BlurOperator
from train import PROJECT_ROOT, SynthDataset, load_run, srgb_to_linear_t, linear_to_srgb_t

OUT = os.path.join(PROJECT_ROOT, "outputs", "final")
CONDS = ["clean", "zero_motion", "motion_noise_0.1", "motion_noise_0.2", "motion_noise_0.5",
         "motion_scale_0.8", "motion_scale_1.25", "depth_scale_0.5", "depth_scale_2.0",
         "depth_noise_0.3", "depth_lowres_8", "depth_lowres_32"]


def geo(b, dev):
    return [b[k].to(dev) for k in ("depth", "v", "omega", "T", "K")]


@torch.no_grad()
def rl_robust(dl, dev, iters=10):
    rows = []
    for cond in CONDS:
        vals = []
        for batch in dl:
            i = int(batch["idx"][0])
            b = perturb(batch, cond, seed=1000 + i)
            op = BlurOperator(*geo(b, dev))
            y = srgb_to_linear_t(batch["blur"].to(dev)).float()
            x = y.clone()
            for _ in range(iters):
                x = (x * op.AT(y / op.A(x).clamp_min(1e-4)) / op.colsum).clamp_min(0)
            vals.append(psnr8(linear_to_srgb_t(x.clamp(0, 1)), batch["sharp"].to(dev)))
        rows.append(dict(method=f"rl{iters}", condition=cond, psnr=float(np.mean(vals))))
        print(rows[-1], flush=True)
    return rows


@torch.no_grad()
def op_n(run, ns, dl, dev):
    model, name, cfg, _ = load_run(run, dev)
    amp = cfg["amp"]
    rows = []
    for n in ns:
        vals = []
        for batch in dl:
            op = BlurOperator(*geo(batch, dev), N=n)
            y = srgb_to_linear_t(batch["blur"].to(dev))
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                out = linear_to_srgb_t(model(y, op).float())
            vals.append(psnr8(out, batch["sharp"].to(dev)))
        rows.append(dict(run=os.path.basename(run.rstrip("/")), N=n, psnr=float(np.mean(vals))))
        print(rows[-1], flush=True)
    return rows


def write(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl-robust", action="store_true")
    ap.add_argument("--op-n", nargs="*", type=int, default=[])
    ap.add_argument("--run", default="ours", help="folder in runs/")
    ap.add_argument("--max-items", type=int)
    a = ap.parse_args()
    dev = torch.device("cuda")
    ds = SynthDataset("test", False, max_items=a.max_items, preload=True)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    if a.rl_robust:
        write("rl_robust.csv", rl_robust(dl, dev))
    if a.op_n:
        write("op_n.csv", op_n(a.run, a.op_n, dl, dev))


if __name__ == "__main__":
    main()
