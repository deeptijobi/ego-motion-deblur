"""
Final-report metrics beyond evaluation.py (test split), per image and model:

  lpips       LPIPS (AlexNet, v0.1), perceptual distance, lower is better
  ssim_rgb    SSIM as in evaluation.py: RGB, 7x7 uniform window (skimage default)
  ssim_y      SSIM as usually reported in deblurring papers: luminance Y (BT.601),
              11x11 Gaussian window, sigma 1.5, population covariance (Wang et al. 2004)
  psnr_y      PSNR on the same Y channel
  bias        mean(pred) - mean(gt): global brightness / normalization offset
  hf_ratio    high-frequency energy of pred / of gt (Laplacian), <1 = over-smoothed

Same 32 px border and 8-bit images as evaluation.py.
  python metrics_extra.py --models nafnet nafnet_motion ours ...   (predictions in preds/<model>)
Writes outputs/final/metrics_extra_test.csv and prints a table.
"""
import argparse
import csv
import os

import lpips
import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from skimage.metrics import structural_similarity

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTH_ROOT = os.path.join(PROJECT_ROOT, "synth")
B = 32


def parse_model(m):
    """'name' -> predictions in preds/<name>; 'name=folder' -> predictions in that folder."""
    n, _, folder = m.partition("=")
    return n, os.path.abspath(folder) if folder else os.path.join(PROJECT_ROOT, "preds", n)


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)[B:-B, B:-B] / 255.0


def y_of(img):
    return img @ np.array([0.299, 0.587, 0.114])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="model names (preds/<name>) or name=pred_folder")
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "outputs", "final", "metrics_extra_test.csv"))
    a = ap.parse_args()
    models = [("blurry", SYNTH_ROOT)] + [parse_model(m) for m in a.models]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    to_t = lambda x: torch.from_numpy(x.transpose(2, 0, 1)[None]).float().to(dev) * 2 - 1

    with open(os.path.join(SYNTH_ROOT, "test", "index.csv")) as f:
        rows = list(csv.DictReader(f))
    res = []
    for i, row in enumerate(rows, 1):
        gt = load(os.path.join(SYNTH_ROOT, row["sharp"]))
        gy = y_of(gt); gt_t = to_t(gt)
        hf_gt = np.mean(ndimage.laplace(gy) ** 2)
        for name, root in models:
            p = load(os.path.join(root, row["blur"]))
            py = y_of(p)
            with torch.no_grad():
                lp = net(to_t(p), gt_t).item()
            res.append(dict(
                model=name, traj=row["traj"], frame=row["frame"], k=row["k"], T=float(row["T"]),
                lpips=lp,
                ssim_rgb=structural_similarity(p, gt, channel_axis=-1, data_range=1.0),
                ssim_y=structural_similarity(py, gy, data_range=1.0, gaussian_weights=True, sigma=1.5,
                                             use_sample_covariance=False),
                psnr_y=10 * np.log10(1.0 / max(np.mean((py - gy) ** 2), 1e-10)),
                psnr=10 * np.log10(1.0 / max(np.mean((p - gt) ** 2), 1e-10)),
                bias=float(p.mean() - gt.mean()),
                hf_ratio=float(np.mean(ndimage.laplace(py) ** 2) / hf_gt)))
        if i % 100 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=res[0].keys()); w.writeheader(); w.writerows(res)

    keys = ["psnr", "ssim_rgb", "psnr_y", "ssim_y", "lpips", "bias", "hf_ratio"]
    print(f"\n{'model':20s}" + "".join(f"{k:>10s}" for k in keys))
    for name, _ in models:
        s = [r for r in res if r["model"] == name]
        print(f"{name:20s}" + "".join(f"{np.mean([r[k] for r in s]):10.4f}" for k in keys))
    # how well do the metrics agree across images? (Spearman, all models pooled)
    from scipy.stats import spearmanr
    ps = [r["psnr"] for r in res]
    print("\nSpearman vs PSNR across all images and models:",
          {k: round(spearmanr(ps, [r[k] for r in res]).statistic, 3) for k in ("ssim_rgb", "ssim_y", "lpips")})


if __name__ == "__main__":
    main()
