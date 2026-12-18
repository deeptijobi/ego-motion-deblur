"""
Demo: deblur the three test images in demo_data/ (one per exposure T = 0.25, 0.5, 1.0) with
trained models and print their PSNR / SSIM. Needs only the model weights (see README.txt,
"Trained weights"), not the TartanAir data.

  python demo.py                                   # models: nafnet nafnet_motion ours
  python demo.py --models ours ours_K8 nafnet_motion_w32 --cpu

Each model is loaded from runs/<model>/best.pt. Writes demo_output.png (crops: blurry input,
every model, sharp target) next to this file. Runs in a few seconds on a GPU and in about a
minute on a CPU.
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "deblur"))

from evaluation import crop_border, psnr, ssim   # noqa: E402  (same metrics as the paper)
from train import load_run, run_model            # noqa: E402


def load_sample(prefix):
    """Same tensors as train.SynthDataset for a full test frame, with a batch dimension."""
    rgb = lambda s: torch.from_numpy(np.asarray(Image.open(f"{prefix}_{s}.png").convert("RGB"))
                                     .transpose(2, 0, 1).astype(np.float32) / 255.0)[None]
    m = np.load(f"{prefix}_meta.npz")
    t = lambda k: torch.from_numpy(np.asarray(m[k], dtype=np.float32))[None]
    return dict(blur=rgb("blur"), sharp=rgb("sharp"), depth=t("depth"), K=t("K"),
                v=t("v"), omega=t("omega"), T=t("T").reshape(1))


def to_np(x):
    return x[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["nafnet", "nafnet_motion", "ours"],
                    help="folders in runs/ that contain best.pt")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    prefixes = sorted(p[:-len("_meta.npz")] for p in glob.glob(os.path.join(HERE, "demo_data", "*_meta.npz")))
    samples = sorted((load_sample(p) for p in prefixes), key=lambda s: float(s["T"]))
    q = lambda x: np.round(to_np(x) * 255) / 255           # 8-bit, as the saved predictions

    rows = [[to_np(s["blur"]) for s in samples]]
    print(f"{'model':20s}" + "".join(f"{f'T={float(s['T']):g}':>16s}" for s in samples))
    print(f"{'blurry input':20s}" + "".join(
        f"{psnr(crop_border(q(s['blur'])), crop_border(to_np(s['sharp']))):8.2f} / "
        f"{ssim(crop_border(q(s['blur'])), crop_border(to_np(s['sharp']))):.3f}" for s in samples))
    for run in a.models:
        model, name, cfg, _ = load_run(run, dev)
        amp = cfg["amp"] and dev.type == "cuda"
        outs, cells = [], []
        with torch.no_grad():
            for s in samples:
                out = run_model(model, name, s, dev, amp, cfg["amp_dtype"]).cpu()
                p, g = crop_border(q(out)), crop_border(to_np(s["sharp"]))
                cells.append(f"{psnr(p, g):8.2f} / {ssim(p, g):.3f}")
                outs.append(to_np(out))
        print(f"{run:20s}" + "".join(cells))
        rows.append(outs)
    rows.append([to_np(s["sharp"]) for s in samples])

    # figure: a 160 x 160 crop of each image (where the blurry input differs most from the target)
    crops = []
    for j, s in enumerate(samples):
        err = np.abs(to_np(s["blur"]) - to_np(s["sharp"])).mean(-1)
        c = 160
        best = max(((y, x) for y in range(32, err.shape[0] - c - 32, 16) for x in range(32, err.shape[1] - c - 32, 16)),
                   key=lambda yx: err[yx[0]:yx[0] + c, yx[1]:yx[1] + c].mean())
        crops.append(best)
    grid = np.concatenate([np.concatenate([r[j][y:y + 160, x:x + 160] for r in rows], axis=1)
                           for j, (y, x) in enumerate(crops)], axis=0)
    Image.fromarray((grid * 255).round().astype(np.uint8)).save(os.path.join(HERE, "demo_output.png"))
    print("columns of demo_output.png: blurry | " + " | ".join(a.models) + " | sharp;  rows: T = 0.25, 0.5, 1.0")


if __name__ == "__main__":
    main()
