"""
Final-report analysis of the trained models (test split, GPU):

  --cost   parameters, FLOPs per 480x640 image (torch FlopCounterMode: convs/matmuls of the
           networks; the warp operator's grid_sample is not counted and is reported via time),
           mean inference time per image and peak GPU memory.
  --steps  for an unrolled run: PSNR of the estimate after every data step and every denoiser
           step (x_0 = y ... x_K), with the learned step sizes.
  --test-k the same unrolled run evaluated with a different number of steps at test time
           (K' < K: first K' steps; K' > K: step sizes repeat cyclically, alpha_{k mod K}).

Metrics as evaluation.py (8-bit, 32 px border). Writes outputs/final/{cost,steps,test_k}.csv.
  python analyze_steps.py --cost --runs nafnet nafnet_motion ours ours_K8 ...   (folders in runs/)
  python analyze_steps.py --steps --test-k 3 5 8 10 --runs ours
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

from model import BlurOperator, motion_field
from train import PROJECT_ROOT, SynthDataset, load_run, run_model, srgb_to_linear_t, linear_to_srgb_t

OUT = os.path.join(PROJECT_ROOT, "outputs", "final")
BORDER = 32


def psnr8(pred, sharp):
    p = (pred.clamp(0, 1) * 255).round() / 255
    s = BORDER
    mse = ((p[..., s:-s, s:-s] - sharp[..., s:-s, s:-s]) ** 2).mean().item()
    return 10 * np.log10(1.0 / max(mse, 1e-10))


def write(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)


@torch.no_grad()
def cost(runs, dl, device, n_time=100):
    rows = []
    for run in runs:
        model, name, cfg, _ = load_run(run, device)
        amp = cfg["amp"] and device.type == "cuda"
        batch = next(iter(dl))
        with FlopCounterMode(display=False) as fc:
            run_model(model, name, batch, device, amp, cfg["amp_dtype"])
        flops = fc.get_total_flops()
        for i, b in enumerate(dl):                       # warm-up
            run_model(model, name, b, device, amp, cfg["amp_dtype"])
            if i == 10:
                break
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        ts = []
        for i, b in enumerate(dl):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            run_model(model, name, b, device, amp, cfg["amp_dtype"])
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
            if i + 1 == n_time:
                break
        r = dict(run=os.path.basename(run.rstrip("/")), model=name, width=cfg["width"],
                 steps=cfg["n_steps"] if name.startswith("ours") else "",
                 params_M=sum(p.numel() for p in model.parameters()) / 1e6,
                 gflops=flops / 1e9, ms_per_image=1000 * float(np.median(ts)),
                 peak_mem_GB=torch.cuda.max_memory_allocated() / 2**30)
        print(r, flush=True); rows.append(r)
    write("cost.csv", rows)


@torch.no_grad()
def unrolled(run, dl, device, ks, do_steps):
    model, name, cfg, _ = load_run(run, device)
    assert name in ("ours", "ours_motion")
    amp = cfg["amp"] and device.type == "cuda"
    K = model.n_steps
    alphas = model.alphas().tolist()
    print("alphas", [round(a, 3) for a in alphas])
    step_rows, k_acc = [], {k: [] for k in ks}
    for batch in dl:
        sharp = batch["sharp"].to(device)
        geo = [batch[k].to(device) for k in ("depth", "v", "omega", "T", "K")]
        op = BlurOperator(*geo)
        if name == "ours_motion":
            op.motion = motion_field(*geo)
        y = srgb_to_linear_t(batch["blur"].to(device))
        r = dict(T=float(batch["T"][0]), extent_p95=float(batch["extent_p95"][0])
                 if "extent_p95" in batch else "", x0=psnr8(linear_to_srgb_t(y), sharp))
        for kk in sorted(set(ks) | ({K} if do_steps else set())):
            x = y
            for k in range(kk):
                a = alphas[k % K]
                x = x.float() - a * op.AT(op.A(x.float()) - y.float()) / op.colsum
                if do_steps and kk == K:
                    r[f"data{k + 1}"] = psnr8(linear_to_srgb_t(x), sharp)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    x = model.denoiser(x, op.motion) if name == "ours_motion" else model.denoiser(x)
                x = x.float()
                if do_steps and kk == K:
                    r[f"den{k + 1}"] = psnr8(linear_to_srgb_t(x), sharp)
            if kk in k_acc:
                k_acc[kk].append(psnr8(linear_to_srgb_t(x), sharp))
        step_rows.append(r)
    tag = os.path.basename(run.rstrip("/"))
    if do_steps:
        write(f"steps_{tag}.csv", step_rows)
        keys = [c for c in step_rows[0] if c == "x0" or c.startswith(("data", "den"))]
        print("mean PSNR after each half-step:")
        for c in keys:
            print(f"  {c:6s} {np.mean([r[c] for r in step_rows]):6.2f}")
    if ks:
        rows = [dict(run=tag, trained_K=K, test_K=k, psnr=float(np.mean(v))) for k, v in k_acc.items()]
        for r in rows:
            print(r)
        write(f"test_k_{tag}.csv", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--cost", action="store_true")
    ap.add_argument("--steps", action="store_true")
    ap.add_argument("--test-k", nargs="*", type=int, default=[])
    ap.add_argument("--max-items", type=int)
    a = ap.parse_args()
    device = torch.device("cuda")
    ds = SynthDataset("test", False, max_items=a.max_items, preload=True)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    if a.cost:
        cost(a.runs, dl, device)
    if a.steps or a.test_k:
        for run in a.runs:
            unrolled(run, dl, device, a.test_k, a.steps)


if __name__ == "__main__":
    main()
