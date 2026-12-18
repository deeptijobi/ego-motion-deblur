"""
Classical non-blind iterative deconvolution baselines with the SAME known operator A as ours
(no learning): the "physics-only" reconstruction.

  SART (preconditioned Landweber):  x <- x - alpha * A^T(Ax - y) / A^T(1)
  Richardson-Lucy (multiplicative):  x <- x * A^T(y / Ax) / A^T(1)

Both start from x0 = y in linear light. Both are semi-convergent on noisy data (noise is amplified
after some iterations), so the number of iterations is chosen on val and then applied to test.

  python classical_baseline.py            # val sweep, then test at the best iteration count
Writes outputs/classical_<split>.csv (one row per image, method, iteration count).
"""
import csv
import os

import torch
from torch.utils.data import DataLoader

from model import BlurOperator
from train import PROJECT_ROOT, SynthDataset, srgb_to_linear_t, linear_to_srgb_t

BORDER = 32
CHECK = [0, 1, 2, 3, 5, 10, 20, 30, 50, 100]
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")


def psnr_each(pred, gt):
    p = pred.clamp(0, 1)[..., BORDER:-BORDER, BORDER:-BORDER]
    p = torch.round(p * 255) / 255                      # 8-bit output, as in evaluation.py
    g = gt[..., BORDER:-BORDER, BORDER:-BORDER]
    mse = ((p - g) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return (10 * torch.log10(1 / mse)).tolist()


@torch.no_grad()
def run(split, device):
    ds = SynthDataset(split, train=False)
    rows = []
    for batch in DataLoader(ds, batch_size=1, num_workers=4):
        r = ds.rows[batch["idx"].item()]
        op = BlurOperator(batch["depth"].to(device), batch["v"].to(device), batch["omega"].to(device),
                          batch["T"].to(device), batch["K"].to(device))
        y = srgb_to_linear_t(batch["blur"].to(device)).float()
        gt = batch["sharp"].to(device)
        for method in ("sart", "rl"):
            x = y.clone()
            for it in range(max(CHECK) + 1):
                if it in CHECK:
                    rows.append(dict(split=split, traj=r["traj"], frame=r["frame"], k=r["k"], T=r["T"],
                                     extent_p95=r["extent_p95"], method=method, iters=it,
                                     psnr=psnr_each(linear_to_srgb_t(x.clamp(0, 1)), gt)[0]))
                if method == "sart":
                    x = x - op.AT(op.A(x) - y) / op.colsum
                else:
                    x = x * op.AT(y / op.A(x).clamp_min(1e-4)) / op.colsum
                    x = x.clamp_min(0)
        if len(rows) % 2000 < 2 * len(CHECK):
            print(split, len(rows) // (2 * len(CHECK)), "/", len(ds), flush=True)
    return rows


def main():
    device = torch.device("cuda")
    os.makedirs(OUT_DIR, exist_ok=True)
    for split in ("val", "test"):
        rows = run(split, device)
        with open(os.path.join(OUT_DIR, f"classical_{split}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print(f"\n{split}: mean PSNR by iteration count")
        for m in ("sart", "rl"):
            print(m, "  ".join(f"{it}:{sum(r['psnr'] for r in rows if r['method']==m and r['iters']==it) / len([r for r in rows if r['method']==m and r['iters']==it]):.2f}" for it in CHECK))


if __name__ == "__main__":
    main()
