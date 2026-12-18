"""
Sanity check for the geometry: predict flow t -> t+1 from depth + poses + K and
compare to TartanAir's GT flow. Median EPE should be well under 1 px, otherwise
the pose / NED conversion / projection code is wrong.

python flow_test.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt

from velocities import load_poses, ned_to_optical

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEQ_DIR = os.path.join(PROJECT_ROOT, "data", "office", "Hard", "P000")
POSE_FILE = f"{SEQ_DIR}/pose_left.txt"
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")


def depth_path(t):
    return f"{SEQ_DIR}/depth_left/{t:06d}_left_depth.npy"


def flow_path(t):
    return f"{SEQ_DIR}/flow/{t:06d}_{t + 1:06d}_flow.npy"


def mask_path(t):
    return f"{SEQ_DIR}/flow/{t:06d}_{t + 1:06d}_mask.npy"


# intrinsics from tartanair_tools/data_type.md
FX, FY, CX, CY = 320.0, 320.0, 320.0, 240.0
H, W = 480, 640
K = np.array([[FX, 0.0, CX],
              [0.0, FY, CY],
              [0.0, 0.0, 1.0]])
DEPTH_CLAMP = 100.0


def pixel_grid():
    """Pixel coords u (column), v (row), each (H, W)."""
    u, v = np.meshgrid(np.arange(W, dtype=np.float64),
                       np.arange(H, dtype=np.float64), indexing="xy")
    return u, v


def backproject(Z, K):
    """X = Z * K^-1 [u, v, 1]. Z is (H, W), returns (H, W, 3)."""
    u, v = pixel_grid()
    p_h = np.stack([u, v, np.ones_like(u)], axis=-1)  # (H, W, 3)
    rays = p_h @ np.linalg.inv(K).T
    return rays * Z[..., None]


def transform_points(X, T_rel):
    """Points in camera t -> camera t+1. T_rel = inv(T_t) @ T_t+1, X' = R^T (X - t)."""
    R_rel = T_rel[:3, :3]
    t_rel = T_rel[:3, 3]
    # row-vector form of R^T (X - t)
    return (X - t_rel) @ R_rel


def project(X, K):
    """p = K X / z, (H, W, 3) -> (H, W, 2). Points behind the camera become NaN."""
    p = X @ K.T
    z = p[..., 2:3]
    uv = p[..., :2] / np.where(z > 1e-6, z, np.nan)
    return uv


def predict_flow(t, T_opt):
    """Flow t -> t+1, (H, W, 2) as (du, dv)."""
    Z = np.minimum(np.load(depth_path(t)), DEPTH_CLAMP)

    T_rel = np.linalg.inv(T_opt[t]) @ T_opt[t + 1]
    X = backproject(Z, K)
    X2 = transform_points(X, T_rel)
    p2 = project(X2, K)
    u, v = pixel_grid()
    return p2 - np.stack([u, v], axis=-1)


def evaluate(t, T_opt, save_map=False):
    flow_pred = predict_flow(t, T_opt)
    flow_gt = np.load(flow_path(t))
    mask = np.load(mask_path(t))

    if t == 0:
        print("flow_gt shape:", flow_gt.shape, flow_gt.dtype)
        vals, counts = np.unique(mask, return_counts=True)
        print("mask values / pixel counts:", dict(zip(vals.tolist(), counts.tolist())))

    # assuming mask == 0 means valid (should be most of the image, see the print above)
    valid = (mask == 0) & np.isfinite(flow_pred).all(axis=-1)

    epe = np.linalg.norm(flow_pred - flow_gt, axis=-1)
    e = epe[valid]
    print(f"pair {t:4d}->{t + 1:<4d}  valid {valid.mean():5.1%}   "
          f"EPE median {np.median(e):.4f}  mean {e.mean():.4f}  "
          f"95th {np.percentile(e, 95):.4f} px   "
          f"|gt flow| median {np.median(np.linalg.norm(flow_gt, axis=-1)[valid]):.2f} px")

    if save_map:
        import os
        os.makedirs(OUT_DIR, exist_ok=True)
        m = np.where(valid, epe, np.nan)
        plt.figure(figsize=(8, 5))
        plt.imshow(m, vmin=0, vmax=1, cmap="magma")
        plt.colorbar(label="endpoint error (px)")
        plt.title(f"Flow EPE, pair {t}->{t + 1}")
        plt.savefig(f"{OUT_DIR}/flow_epe_{t:06d}.png", dpi=120, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    T_opt = ned_to_optical(load_poses(POSE_FILE))

    for t in [0, 100, 300, 500, 700]:
        evaluate(t, T_opt, save_map=(t == 100))