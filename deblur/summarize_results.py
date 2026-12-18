"""
Main results table of the report from outputs/eval_test.csv (written by evaluation.py):
mean PSNR / SSIM per model and exposure, mean +- std over the three training seeds,
and paired per-image bootstrap 95 % confidence intervals of PSNR / SSIM differences.

Run:  python summarize_results.py            (after evaluation.py --models ...)
Writes outputs/summary_test.txt as well as printing it.
"""
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(PROJECT_ROOT, "outputs", "eval_test.csv")
KEY = ["traj", "frame", "k"]
PAIRS = [("ours", "nafnet"), ("ours", "nafnet_motion"), ("ours_s1", "nafnet_motion_s1"),
         ("ours_s2", "nafnet_motion_s2"), ("ours_w32", "nafnet_w32"), ("ours_w32", "nafnet_motion_w32"),
         ("ours_w32", "ours"), ("ours_K8", "ours"), ("ours_K3", "ours"), ("ours_K8", "nafnet_motion_w32"),
         ("ours_motion", "ours"), ("ours_motion", "nafnet_motion"),
         ("ours_aug", "ours"), ("nafnet_motion_aug", "nafnet_motion")]


def paired(df, a, b, rng, n=5000):
    x = df[df.model == a].set_index(KEY)
    y = df[df.model == b].set_index(KEY).reindex(x.index)
    out = []
    for m in ("psnr", "ssim"):
        d = (x[m] - y[m]).dropna().values
        bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
        out.append((d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), np.mean(d > 0)))
    return out


def main():
    df = pd.read_csv(CSV).drop_duplicates(subset=["model"] + KEY)
    lines = []
    p = lambda s="": lines.append(s)
    Ts = sorted(df["T"].unique())
    p(f"PSNR (dB) / SSIM, test ({df[df.model == 'blurry'].shape[0]} images)")
    p(f"{'model':20s}" + "".join(f"{f'T={T:g}':>15s}" for T in Ts) + f"{'all':>15s}")
    for m in df.model.unique():
        s = df[df.model == m]
        cells = [s[s["T"] == T] for T in Ts] + [s]
        p(f"{m:20s}" + "".join(f"{c.psnr.mean():8.2f} /{c.ssim.mean():.3f}" for c in cells))

    p("\nmean +- std over seeds 0, 1, 2 (all test images)")
    for base in ("ours", "nafnet", "nafnet_motion"):
        ms = [base, f"{base}_s1", f"{base}_s2"]
        if all(m in set(df.model) for m in ms):
            ps = [df[df.model == m].psnr.mean() for m in ms]
            ss = [df[df.model == m].ssim.mean() for m in ms]
            p(f"{base:20s} PSNR {np.mean(ps):.2f} +- {np.std(ps, ddof=1):.2f}   "
              f"SSIM {np.mean(ss):.3f} +- {np.std(ss, ddof=1):.3f}")

    rng = np.random.default_rng(0)
    p("\npaired bootstrap (per image), 95% CI; 'win' = share of images where a > b")
    for a, b in PAIRS:
        if {a, b} <= set(df.model):
            (dp, lp, hp, w), (ds, ls, hs, _) = paired(df, a, b, rng)
            p(f"{a + ' - ' + b:36s} PSNR {dp:+.2f} [{lp:+.2f},{hp:+.2f}] win {w * 100:4.1f}%   "
              f"SSIM {ds:+.4f} [{ls:+.4f},{hs:+.4f}]")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(PROJECT_ROOT, "outputs", "summary_test.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
