"""
Final-report CPU analyses on saved test predictions.

1. Depth edges: pixels within 4 px of a depth discontinuity (|log Z| jump > 0.1 between
   neighbours) are where the warp model is wrong (occlusion / disocclusion; neither the
   synthesis nor the operator models it). PSNR there vs. elsewhere, per model.
2. Frequency bands: error energy per radial frequency band of the luminance FFT; reported as
   the fraction of the blurry input's error in that band that a model removes,
   1 - E_model(band) / E_blurry(band) (negative = the model adds error there).
3. Block bootstrap: 95 % CI of PSNR differences resampling whole frames (all exposures of a
   frame together) and whole trajectories, instead of single images.

  python analyze_more.py --models nafnet nafnet_motion ours ...   (predictions in preds/<model>;
  the block bootstrap reads outputs/eval_test.csv from evaluation.py)
"""
import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTH = os.path.join(PROJECT_ROOT, "synth")
OUT = os.path.join(PROJECT_ROOT, "outputs", "final")
B = 32
def parse_model(m):
    """'name' -> predictions in preds/<name>; 'name=folder' -> predictions in that folder."""
    n, _, folder = m.partition("=")
    return n, os.path.abspath(folder) if folder else os.path.join(PROJECT_ROOT, "preds", n)


BANDS = [(0, .05), (.05, .1), (.1, .2), (.2, .35), (.35, .71)]   # cycles / px (radial)


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)[B:-B, B:-B] / 255.0


def y_of(x):
    return x @ np.array([0.299, 0.587, 0.114])


def work(args):
    row, models = args
    gt = load(os.path.join(SYNTH, row["sharp"]))
    Z = np.load(os.path.join(SYNTH, row["meta"]))["depth"][B:-B, B:-B]
    lz = np.log(np.clip(Z, 0.05, None))
    jump = np.maximum(np.abs(np.diff(lz, axis=0, append=lz[-1:])), np.abs(np.diff(lz, axis=1, append=lz[:, -1:])))
    dedge = ndimage.binary_dilation(jump > 0.1, iterations=4)
    gy = y_of(gt)
    h, w = gy.shape
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    rad = np.hypot(fy, fx)
    out = []
    for name, root in models:
        p = load(os.path.join(SYNTH if name == "blurry" else root, row["blur"]))
        e2 = ((p - gt) ** 2).mean(-1)
        F = np.abs(np.fft.fft2(y_of(p) - gy)) ** 2
        r = dict(model=name, traj=row["traj"], frame=row["frame"], k=row["k"], T=float(row["T"]),
                 frac_depth_edge=float(dedge.mean()),
                 psnr_dedge=10 * np.log10(1 / max(e2[dedge].mean(), 1e-10)) if dedge.any() else np.nan,
                 psnr_rest=10 * np.log10(1 / max(e2[~dedge].mean(), 1e-10)),
                 psnr=10 * np.log10(1 / max(e2.mean(), 1e-10)))
        for i, (lo, hi) in enumerate(BANDS):
            r[f"band{i}"] = float(F[(rad >= lo) & (rad < hi)].sum())
        out.append(r)
    return out


def block_ci(df, a, b, unit, n=5000, seed=0):
    x = df[df.model == a].set_index(["traj", "frame", "k"]).psnr
    y = df[df.model == b].set_index(["traj", "frame", "k"]).psnr
    d = (x - y.reindex(x.index)).dropna().reset_index()
    d.columns = ["traj", "frame", "k", "d"]
    g = d.groupby(["traj", "frame"] if unit == "frame" else ["traj"]).d
    s, c = g.sum().values, g.count().values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (n, len(s)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return d.d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    models = [("blurry", None)] + [parse_model(m) for m in a.models]
    with open(os.path.join(SYNTH, "test", "index.csv")) as f:
        rows = list(csv.DictReader(f))
    with Pool(a.workers) as p:
        res = [r for ch in p.imap(work, [(r, models) for r in rows], chunksize=8) for r in ch]
    df = pd.DataFrame(res)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "more_test.csv"), index=False)

    print(f"depth-edge pixels: {df[df.model == 'blurry'].frac_depth_edge.mean() * 100:.1f}% of the image")
    print(f"\n{'model':20s}{'all':>8s}{'d-edge':>8s}{'rest':>8s}{'gain de':>9s}{'gain rest':>10s}")
    bl = df[df.model == "blurry"]
    for n, _ in models:
        s = df[df.model == n]
        print(f"{n:20s}{s.psnr.mean():8.2f}{s.psnr_dedge.mean():8.2f}{s.psnr_rest.mean():8.2f}"
              f"{s.psnr_dedge.mean() - bl.psnr_dedge.mean():+9.2f}{s.psnr_rest.mean() - bl.psnr_rest.mean():+10.2f}")

    print("\nfraction of the blurry input's error energy removed, per frequency band (cycles/px)")
    print(f"{'model':20s}" + "".join(f"{f'{lo:g}-{hi:g}':>11s}" for lo, hi in BANDS))
    eb = [bl[f"band{i}"].sum() for i in range(len(BANDS))]
    for n, _ in models[1:]:
        s = df[df.model == n]
        print(f"{n:20s}" + "".join(f"{1 - s[f'band{i}'].sum() / eb[i]:11.3f}" for i in range(len(BANDS))))

    # block bootstrap on the full per-image eval CSVs (all AICR runs + local ablations)
    ev = pd.read_csv(os.path.join(PROJECT_ROOT, "outputs", "eval_test.csv"))
    print("\nPSNR difference, 95% CI: per-image vs frame-block vs trajectory-block bootstrap")
    for x, y in [("ours", "nafnet"), ("ours", "nafnet_motion"), ("ours_s1", "nafnet_motion_s1"),
                 ("ours_s2", "nafnet_motion_s2"), ("ours_w32", "nafnet_motion_w32"), ("ours_K8", "ours")]:
        if not {x, y} <= set(ev.model):
            continue
        out = []
        for unit in ("frame", "traj"):
            m, lo, hi, nb = block_ci(ev, x, y, unit)
            out.append(f"{unit}({nb}) [{lo:+.2f},{hi:+.2f}]")
        print(f"{x} - {y}: {m:+.2f}  " + "  ".join(out))


if __name__ == "__main__":
    main()
