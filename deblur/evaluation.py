"""
PSNR / SSIM per exposure on the test set for the blurry input and each model in preds/.

GT is synth/.../sharp (same gain as the blurry input), not the raw TartanAir frame.
BORDER px are cropped on each side since the warp padding is unreliable there.

python evaluation.py [--models ours nafnet ...]   (run train.py --model <m> --predict first)
Writes outputs/eval_<split>.csv, one row per image and model. Needs scikit-image.
"""
import csv
import os

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTH_ROOT = os.path.join(PROJECT_ROOT, "synth")
PREDS_ROOT = os.path.join(PROJECT_ROOT, "preds")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

SPLIT = "test"
MODELS = ["blurry", "ours", "nafnet"]  # blurry = the input; missing models get skipped
BORDER = 32


def load(path):
    """png -> float64 (H, W, 3) in [0, 1]"""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0


def crop_border(img, b=BORDER):
    return img[b:-b, b:-b]


def psnr(pred, gt):
    """PSNR in dB for images in [0, 1], capped at 100."""
    mse = max(np.mean((pred - gt) ** 2), 1e-10)
    return 10 * np.log10(1.0 / mse)


def ssim(pred, gt):
    return structural_similarity(pred, gt, channel_axis=-1, data_range=1.0)


def pred_path(model, row):
    if model == "blurry":
        return os.path.join(SYNTH_ROOT, row["blur"])
    return os.path.join(PREDS_ROOT, model, row["blur"])


def evaluate():
    """PSNR/SSIM for every test image and model, saved to outputs/eval_<split>.csv."""
    index_path = os.path.join(SYNTH_ROOT, SPLIT, "index.csv")
    with open(index_path, "r", newline="") as f:
        rows = list(csv.DictReader(f))

    models = [m for m in MODELS
              if m == "blurry" or os.path.isdir(os.path.join(PREDS_ROOT, m))]
    print(f"evaluating {models} on {len(rows)} {SPLIT} images", flush=True)

    results = []
    for i, row in enumerate(rows, start=1):
        gt = crop_border(load(os.path.join(SYNTH_ROOT, row["sharp"])))
        for model in models:
            pred = crop_border(load(pred_path(model, row)))
            results.append({
                "model": model,
                "env": row["env"],
                "traj": row["traj"],
                "frame": row["frame"],
                "k": row["k"],
                "T": float(row["T"]),
                "extent_p95": float(row["extent_p95"]),
                "psnr": psnr(pred, gt),
                "ssim": ssim(pred, gt),
            })
        if i % 100 == 0:
            print(f"Evaluated {i}/{len(rows)} rows", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    output_path = os.path.join(OUT_DIR, f"eval_{SPLIT}.csv")
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved evaluation results to {output_path}")
    return results


def summarize(results):
    """Print mean PSNR / SSIM per model and exposure, then the gain over blurry."""
    models = [m for m in MODELS if any(r["model"] == m for r in results)]
    Ts = sorted({r["T"] for r in results})
    cols = [f"T={T:g}" for T in Ts] + ["all"]

    def mean_of(model, T=None):
        sel = [r for r in results if r["model"] == model and (T is None or r["T"] == T)]
        return np.mean([r["psnr"] for r in sel]), np.mean([r["ssim"] for r in sel])

    table = {m: [mean_of(m, T) for T in Ts] + [mean_of(m)] for m in models}
    n_img = sum(1 for r in results if r["model"] == models[0])

    print(f"\nPSNR (dB) / SSIM, {n_img} {SPLIT} images, {len(Ts)} exposures")
    wid = max(10, max(len(m) for m in models) + 2)
    print(f"{'model':{wid}s}" + "".join(f"{c:18s}" for c in cols))
    for m in models:
        print(f"{m:{wid}s}" + "".join(f"{p:6.2f} / {s:.3f}    " for p, s in table[m]))

    if "blurry" in table and len(models) > 1:
        print("\ngain over blurry")
        for m in models:
            if m == "blurry":
                continue
            gains = [(p - pb, s - sb) for (p, s), (pb, sb) in zip(table[m], table["blurry"])]
            print(f"{m:{wid}s}" + "".join(f"{dp:+6.2f} / {ds:+.3f}   " for dp, ds in gains))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS[1:])
    ap.add_argument("--split", default=SPLIT)
    args = ap.parse_args()
    MODELS = ["blurry"] + [m for m in args.models if m != "blurry"]
    SPLIT = args.split
    summarize(evaluate())