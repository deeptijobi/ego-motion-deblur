"""
Final-report error analysis (test split).

1. Edge vs. flat regions: pixels of the sharp target are split by gradient magnitude
   (Sobel on luminance): "edge" = top 20 %, "flat" = bottom 50 %, per image.
   PSNR is computed on each region separately, to see where each model gains
   (and why PSNR moves while SSIM hardly does).
2. Blur-strength bins: mean PSNR per quintile of extent_p95 (from the eval CSV rows).

Run:  python analyze_regions.py --models nafnet nafnet_motion ours ...   (predictions in preds/<model>)
Writes outputs/final/regions_test.csv (one row per image and model) and prints tables.
Same 32 px border and 8-bit predictions as evaluation.py.
"""
import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy import ndimage

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTH_ROOT = os.path.join(PROJECT_ROOT, "synth")
BORDER = 32
EDGE_Q, FLAT_Q = 0.80, 0.50


def parse_model(m):
    """'name' -> predictions in preds/<name>; 'name=folder' -> predictions in that folder."""
    n, _, folder = m.partition("=")
    return n, os.path.abspath(folder) if folder else os.path.join(PROJECT_ROOT, "preds", n)


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)[BORDER:-BORDER, BORDER:-BORDER] / 255.0


def region_psnr(pred, gt, mask):
    mse = max(np.mean((pred[mask] - gt[mask]) ** 2), 1e-10)
    return 10 * np.log10(1.0 / mse)


def work(args):
    row, models = args
    gt = load(os.path.join(SYNTH_ROOT, row["sharp"]))
    lum = gt @ np.array([0.299, 0.587, 0.114])
    g = np.hypot(ndimage.sobel(lum, 0), ndimage.sobel(lum, 1))
    edge = g >= np.quantile(g, EDGE_Q)
    flat = g <= np.quantile(g, FLAT_Q)
    out = []
    for name, root in models:
        path = os.path.join(SYNTH_ROOT if name == "blurry" else root, row["blur"])
        pred = load(path)
        out.append(dict(model=name, traj=row["traj"], frame=row["frame"], k=row["k"], T=float(row["T"]),
                        extent_p95=float(row["extent_p95"]),
                        psnr_all=region_psnr(pred, gt, np.ones_like(edge)),
                        psnr_edge=region_psnr(pred, gt, edge), psnr_flat=region_psnr(pred, gt, flat)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="model names (preds/<name>) or name=pred_folder")
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "outputs", "final", "regions_test.csv"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    models = [("blurry", None)] + [parse_model(m) for m in a.models]
    with open(os.path.join(SYNTH_ROOT, "test", "index.csv")) as f:
        rows = list(csv.DictReader(f))
    with Pool(a.workers) as p:
        res = [r for chunk in p.imap(work, [(row, models) for row in rows], chunksize=8) for r in chunk]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=res[0].keys()); w.writeheader(); w.writerows(res)

    names = [n for n, _ in models]
    print(f"\nPSNR (dB) by region, {len(rows)} test images (edge = top {100 - EDGE_Q * 100:.0f}% gradient, "
          f"flat = bottom {FLAT_Q * 100:.0f}%)")
    print(f"{'model':20s}{'all':>8s}{'edge':>8s}{'flat':>8s}{'gain edge':>11s}{'gain flat':>11s}")
    base = {k: np.mean([r[k] for r in res if r["model"] == "blurry"]) for k in ("psnr_edge", "psnr_flat")}
    for n in names:
        s = [r for r in res if r["model"] == n]
        e, fl = np.mean([r["psnr_edge"] for r in s]), np.mean([r["psnr_flat"] for r in s])
        print(f"{n:20s}{np.mean([r['psnr_all'] for r in s]):8.2f}{e:8.2f}{fl:8.2f}"
              f"{e - base['psnr_edge']:+11.2f}{fl - base['psnr_flat']:+11.2f}")

    ext = np.array([r["extent_p95"] for r in res if r["model"] == "blurry"])
    edges = np.quantile(ext, [0, .2, .4, .6, .8, 1])
    print("\nPSNR (dB) by blur-strength quintile (extent_p95 px)")
    print(f"{'model':20s}" + "".join(f"{f'{edges[i]:.0f}-{edges[i + 1]:.0f}':>10s}" for i in range(5)))
    for n in names:
        s = [r for r in res if r["model"] == n]
        x = np.array([r["extent_p95"] for r in s]); y = np.array([r["psnr_all"] for r in s])
        b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 4)
        print(f"{n:20s}" + "".join(f"{y[b == i].mean():10.2f}" for i in range(5)))


if __name__ == "__main__":
    main()
