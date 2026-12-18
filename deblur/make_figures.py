"""
Figures of the final report, from the CSVs and predictions the other scripts write.

  python make_figures.py [qual|robust|steps|freq|all]       (default: all)

Inputs (relative to the project folder):
  outputs/eval_test.csv            evaluation.py   (per-image PSNR / SSIM)
  preds/<model>/...                train.py --predict
  outputs/final/robust_test.csv    evaluate_robust.py --out ../outputs/final/robust_test.csv
  outputs/final/steps_ours.csv     analyze_steps.py --steps --runs ours
  outputs/final/more_test.csv      analyze_more.py
Writes figs/*.pdf. A figure whose inputs are missing is skipped.
"""
import glob
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import uniform_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIN = os.path.join(ROOT, "outputs", "final")
OUT = os.path.join(ROOT, "figs")
plt.rcParams.update({"font.size": 9, "font.family": "serif"})


def evals():
    return pd.read_csv(os.path.join(ROOT, "outputs", "eval_test.csv")).drop_duplicates(
        subset=["model", "traj", "frame", "k"])


def qualitative():
    """Main comparison (all 2M parameters). One row per exposure. The image is the one at the
    MEDIAN of the per-image PSNR gap ours - nafnet_motion (a typical case, not a best case);
    the crop is where the blurry input differs most from the sharp target, chosen without
    looking at any model output. Numbers are whole-image PSNR."""
    d = evals()
    cols = [("Blurry", "blurry"), ("NAFNet", "nafnet"), ("NAFNet+motion", "nafnet_motion"),
            ("Ours", "ours"), ("Sharp", None)]
    fig, axs = plt.subplots(3, 5, figsize=(6.6, 4.3))
    S = 128
    for r, k in enumerate(sorted(d.k.unique())):
        p = d[d.k == k].pivot_table(index=["traj", "frame"], columns="model", values="psnr")
        gap = (p["ours"] - p["nafnet_motion"]).sort_values()
        traj, frame = gap.index[len(gap) // 2]
        f = glob.glob(f"{ROOT}/synth/test/*_{traj}/blur/{int(frame):06d}_{k}.png")[0]
        rel = os.path.relpath(f, os.path.join(ROOT, "synth"))
        blur = np.asarray(Image.open(f).convert("RGB"))
        sharp = np.asarray(Image.open(f.replace(f"{os.sep}blur{os.sep}", f"{os.sep}sharp{os.sep}")).convert("RGB"))
        err = np.abs(blur.astype(float) - sharp).mean(-1)[32:-32, 32:-32]
        yy, xx = np.unravel_index(uniform_filter(err, S)[S // 2:-S // 2, S // 2:-S // 2].argmax(),
                                  (err.shape[0] - S, err.shape[1] - S))
        y0, x0 = yy + 32, xx + 32
        T = d[d.k == k]["T"].iloc[0]
        for c, (title, m) in enumerate(cols):
            im = sharp if m is None else blur if m == "blurry" else \
                np.asarray(Image.open(os.path.join(ROOT, "preds", m, rel)).convert("RGB"))
            a = axs[r, c]
            a.imshow(im[y0:y0 + S, x0:x0 + S]); a.set_xticks([]); a.set_yticks([])
            a.set_xlabel("" if m is None else f"{p.loc[(traj, frame), m]:.2f} dB", fontsize=7, labelpad=1)
            if r == 0:
                a.set_title(title, fontsize=8)
            if c == 0:
                a.set_ylabel(f"T = {T:g}", fontsize=8)
        print(f"qualitative T={T:g}: {rel}, crop ({y0},{x0}), ours - nafnet_motion {gap.loc[(traj, frame)]:+.2f} dB")
    fig.tight_layout(pad=0.25, h_pad=0.4, w_pad=0.2)
    fig.savefig(f"{OUT}/qualitative_main.pdf", dpi=300, bbox_inches="tight"); plt.close(fig)


def robust():
    """Test PSNR under perturbed metadata, ours vs nafnet_motion at width 16 and 32."""
    r = pd.read_csv(f"{FIN}/robust_test.csv")
    r["run"] = r.run.map(lambda s: os.path.basename(s.rstrip("/")))
    m = r.groupby(["run", "condition"]).psnr.mean().unstack(0)
    ref = evals().query("model == 'nafnet'").psnr.mean()
    sty = {"ours": ("Ours w16", "#e6550d", "-"), "nafnet_motion": ("NAFNet+motion w16", "#31a354", "-"),
           "ours_w32": ("Ours w32", "#e6550d", "--"), "nafnet_motion_w32": ("NAFNet+motion w32", "#31a354", "--"),
           "ours_aug": ("Ours w16, aug.", "#756bb1", "-"),
           "nafnet_motion_aug": ("NAFNet+motion w16, aug.", "#636363", "-")}
    panels = [("Motion noise (relative)", ["clean", "motion_noise_0.1", "motion_noise_0.2", "motion_noise_0.5"],
               [0, .1, .2, .5], False),
              ("Motion scale", ["motion_scale_0.8", "clean", "motion_scale_1.25"], [0.8, 1.0, 1.25], False),
              ("Depth scale", ["depth_scale_0.5", "clean", "depth_scale_2.0"], [0.5, 1.0, 2.0], True)]
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.1), sharey=True)
    for a, (t, conds, xs, logx) in zip(axs, panels):
        for run, (lab, col, ls) in sty.items():
            if run in m.columns and all(c in m.index for c in conds):
                a.plot(xs, [m.loc[c, run] for c in conds], marker="o", ms=3, color=col, ls=ls, label=lab)
        a.axhline(ref, color="#9ecae1", lw=1, ls=":", label="NAFNet w16 (no metadata)")
        a.set_title(t, fontsize=8); a.spines[["top", "right"]].set_visible(False)
        if logx:
            a.set_xscale("log", base=2); a.set_xticks(xs, [f"{x:g}" for x in xs])
    axs[0].set_ylabel("Test PSNR (dB)")
    axs[0].legend(fontsize=5.5, frameon=False, loc="lower left")
    fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/robustness.pdf", bbox_inches="tight"); plt.close(fig)
    print(m.round(2).to_string())


def steps():
    """PSNR of the estimate after every data (A) and denoiser (D) half-step, unrolled K = 5."""
    s = pd.read_csv(f"{FIN}/steps_ours.csv")
    cols = [c for c in s.columns if c == "x0" or c.startswith(("data", "den"))]
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    for T, c in zip(sorted(s["T"].unique()), ["#fdae6b", "#e6550d", "#a63603"]):
        ax.plot(range(len(cols)), s[s["T"] == T][cols].mean().values, marker="o", ms=3, color=c,
                label=f"T = {T:g}")
    ax.set_xticks(range(len(cols)), ["y"] + [("A" if c.startswith("data") else "D") + c[-1] for c in cols[1:]],
                  fontsize=7)
    ax.set_ylabel("PSNR (dB)"); ax.legend(fontsize=6, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/unrolled_steps.pdf", bbox_inches="tight"); plt.close(fig)


def freq():
    """Share of the blurry input's error energy removed per radial frequency band."""
    d = pd.read_csv(f"{FIN}/more_test.csv")
    bands = [c for c in d.columns if c.startswith("band")]
    labels = ["0-.05", ".05-.1", ".1-.2", ".2-.35", ".35-.71"][:len(bands)]
    eb = d[d.model == "blurry"][bands].sum()
    sty = {"nafnet": ("NAFNet w16", "#9ecae1", "-"), "nafnet_motion": ("NAFNet+motion w16", "#31a354", "-"),
           "ours": ("Ours w16", "#e6550d", "-"), "nafnet_motion_w32": ("NAFNet+motion w32", "#31a354", "--"),
           "ours_K8": ("Ours K=8", "#a63603", "--"), "ours_motion": ("Hybrid", "#756bb1", "-")}
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    for m, (lab, col, ls) in sty.items():
        if m in set(d.model):
            ax.plot(labels, (1 - d[d.model == m][bands].sum() / eb).values, marker="o", ms=3, color=col, ls=ls,
                    label=lab)
    ax.set_xlabel("frequency band (cycles / px)"); ax.set_ylabel("error removed")
    ax.legend(fontsize=5.5, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/frequency_bands.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("qual", qualitative), ("robust", robust), ("steps", steps), ("freq", freq)]:
        if what in (name, "all"):
            try:
                fn()
            except (FileNotFoundError, KeyError, IndexError) as e:
                print(f"skip {name}: {type(e).__name__} {e}")
