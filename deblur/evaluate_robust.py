"""
Robustness to imperfect metadata (HANDOFF limitation 2). Test-time only: the trained
checkpoints are used unchanged; v, omega and depth handed to the model are perturbed.

  python evaluate_robust.py --runs ours nafnet_motion nafnet          # all conditions
  python evaluate_robust.py --runs ours --conditions clean motion_noise_0.2 --max-items 100

Conditions (each applied per test image with a fixed seed, so every run sees the same noise):
  clean                 exact simulator metadata
  motion_noise_<s>      v += s*|v|*g, omega += s*|omega|*g   (g ~ N(0, I/3): relative error ~ s)
  motion_scale_<s>      v, omega multiplied by s          (systematic IMU / exposure-time error)
  depth_scale_<s>       depth multiplied by s             (wrong metric scale, e.g. monocular depth)
  depth_noise_<s>       depth * exp(s*g) per pixel        (noisy depth sensor)
  depth_lowres_<f>      depth down-sampled by f, then up  (low-resolution depth sensor)
  zero_motion           v = omega = 0                     (no metadata at all; A becomes identity)
Models that do not use metadata (nafnet) give the same number in every condition: the reference.

Metrics as in evaluation.py: 8-bit output, 32 px border ignored, vs synth/<split>/.../sharp.
Writes outputs/robust_<split>.csv (one row per image, run, condition) and prints a table.
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train import PROJECT_ROOT, SynthDataset, load_run, run_model

OUT_DIR_DEFAULT = os.path.join(PROJECT_ROOT, "outputs")

BORDER = 32
DEFAULT_CONDITIONS = (
    ["clean", "zero_motion"]
    + [f"motion_noise_{s}" for s in (0.05, 0.1, 0.2, 0.5, 1.0)]
    + [f"motion_scale_{s}" for s in (0.5, 0.8, 1.25, 2.0)]
    + [f"depth_scale_{s}" for s in (0.5, 0.8, 1.25, 2.0)]
    + [f"depth_noise_{s}" for s in (0.1, 0.3)]
    + [f"depth_lowres_{f}" for f in (8, 32)]
)


def perturb(batch, condition, seed):
    """Copy of the batch with v / omega / depth perturbed according to `condition`."""
    b = dict(batch)
    if condition == "clean":
        return b
    g = torch.Generator().manual_seed(seed)
    v, w, Z = batch["v"].clone(), batch["omega"].clone(), batch["depth"].clone()
    if condition == "zero_motion":
        v.zero_(); w.zero_()
    else:
        kind, val = condition.rsplit("_", 1)
        val = float(val)
        if kind == "motion_noise":
            v = v + val * v.norm(dim=1, keepdim=True) * torch.randn(v.shape, generator=g) / 3 ** 0.5
            w = w + val * w.norm(dim=1, keepdim=True) * torch.randn(w.shape, generator=g) / 3 ** 0.5
        elif kind == "motion_scale":
            v, w = v * val, w * val
        elif kind == "depth_scale":
            Z = Z * val
        elif kind == "depth_noise":
            Z = Z * torch.exp(val * torch.randn(Z.shape, generator=g))
        elif kind == "depth_lowres":
            f = int(val)
            small = F.avg_pool2d(Z[:, None], f)
            Z = F.interpolate(small, size=Z.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        else:
            raise ValueError(f"unknown condition {condition!r}")
    b.update(v=v, omega=w, depth=Z.clamp(0.05, 100.0))
    return b


def psnr8(pred, sharp):
    """PSNR of the 8-bit-rounded prediction, border ignored (as evaluation.py)."""
    p = (pred.clamp(0, 1) * 255).round() / 255
    s = BORDER
    mse = ((p[..., s:-s, s:-s] - sharp[..., s:-s, s:-s]) ** 2).mean().item()
    return 10 * np.log10(1.0 / max(mse, 1e-10))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="folders in runs/")
    ap.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-items", type=int)
    ap.add_argument("--out", help="CSV path (default outputs/robust_<split>.csv)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = SynthDataset(args.split, False, max_items=args.max_items, preload=True)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    out_path = args.out or os.path.join(OUT_DIR_DEFAULT, f"robust_{args.split}.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    rows = []
    for run in args.runs:
        model, name, cfg, _ = load_run(run, device)
        amp = cfg["amp"] and device.type == "cuda"
        uses_meta = name != "nafnet"
        conditions = args.conditions if uses_meta else ["clean"]
        for cond in conditions:
            vals = []
            for batch in dl:
                i = int(batch["idx"][0])
                b = perturb(batch, cond, seed=1000 + i)
                out = run_model(model, name, b, device, amp, cfg["amp_dtype"])
                p = psnr8(out, batch["sharp"].to(device))
                r = ds.rows[i]
                rows.append(dict(run=run, model=name, condition=cond, env=r["env"], traj=r["traj"],
                                 frame=r["frame"], k=r["k"], T=float(r["T"]),
                                 extent_p95=float(r["extent_p95"]), psnr=p))
                vals.append(p)
            print(f"{run:24s} {cond:20s} PSNR {np.mean(vals):6.2f} dB  ({len(vals)} images)",
                  flush=True)

    with open(out_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {out_path}")

    # summary: condition x run (metadata-free runs shown once, as the reference)
    print(f"\nmean PSNR (dB), {args.split}")
    runs = list(dict.fromkeys(r["run"] for r in rows))
    cw = max(18, max(len(r) for r in runs) + 2)
    print(f"{'condition':20s}" + "".join(f"{r:>{cw}s}" for r in runs))
    for cond in args.conditions:
        line = f"{cond:20s}"
        for run in runs:
            sel = [r["psnr"] for r in rows if r["run"] == run and
                   (r["condition"] == cond or r["model"] == "nafnet")]
            line += f"{np.mean(sel):{cw}.2f}" if sel else " " * cw
        print(line)


if __name__ == "__main__":
    main()
