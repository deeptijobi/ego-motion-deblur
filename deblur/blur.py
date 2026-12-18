"""
Blur operator: split the exposure T into N instants, warp the sharp image to the camera
pose at each one (depth + motion), and average.

Used for synthesis (N = 64, linear light, saturation, noise) and, with N = 8, as the
reference for operator A in model.py. Geometry comes from flow_test.py, which matches
TartanAir's ground-truth flow.

Units: v in m/frame, omega in rad/frame, T in frames (0.5 = shutter open half the frame).

Run:  python blur.py      (blurs one test frame at a few exposures)
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial.transform import Rotation

from flow_test import K, H, W, DEPTH_CLAMP, backproject, transform_points, project, pixel_grid

# for the self-test
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT= os.path.join (PROJECT_ROOT,"data")
SEQ_DIR = os.path.join(DATA_ROOT, "office", "Hard", "P000")
OUT_DIR =  os.path.join(PROJECT_ROOT, "outputs")
TEST_FRAME = 100


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def subexposure_times(T, N):
    """N times in [-T/2, T/2], centred so the sharp frame is mid-exposure."""
    return np.linspace(-T / 2.0, T / 2.0, N)


def subexposure_pose(v, omega, tau):
    """
    4x4 pose at time tau relative to mid-exposure, constant velocity.
    Same convention as T_rel in flow_test.py.
    """

    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec(tau * omega).as_matrix()
    pose[:3, 3] = tau * v
    return pose


def displacement_fields(Z, v, omega, T, N):
    """Z: (H, W) clamped depth. Returns (N, H, W, 2) pixel displacements (du, dv)."""
    X = backproject(Z, K)

    u, v_pix = pixel_grid()
    p = np.stack([u, v_pix], axis=-1)

    d = np.zeros((N, H, W, 2), dtype=np.float32)

    for n, tau in enumerate(subexposure_times(T, N)):
        pose = subexposure_pose(v, omega, tau)
        X_t = transform_points(X, pose)
        uv = project(X_t, K)
        d[n] = uv - p

    return d


def to_sampling_grid(d):
    """
    grid_sample grids for backward warping, warped_n(p) = I(p - d_n(p)), align_corners=True.
    d: (N, H, W, 2) numpy -> torch (N, H, W, 2). NaNs (behind camera) go to 2.0 so they
    sample the border.
    """
    u, v_pix = pixel_grid()

    src_u = u[None] - d[..., 0]
    src_v = v_pix[None] - d[..., 1]

    x = 2.0 * src_u / (W - 1) - 1.0
    y = 2.0 * src_v / (H - 1) - 1.0

    grid = np.stack([x, y], axis=-1)  # x first
    grid = np.nan_to_num(grid, nan=2.0)
    return torch.from_numpy(grid).float()


def blur_linear(I_lin, grids):
    """
    I_lin: (3, H, W) linear image, grids: (N, H, W, 2). Returns (3, H, W).
    model.py's operator has to use the same grid_sample settings.
    """
    N = grids.shape[0]

    batch = I_lin.unsqueeze(0).expand(N, -1, -1, -1)

    warped = F.grid_sample(batch, grids, mode="bilinear",
                           padding_mode="border", align_corners=True)

    return warped.mean(dim=0)


# camera effects, synthesis only
def saturate_and_noise(B_lin, rng, gain=1.0, shot=1e-4, read=1e-3):
    """Clip, then add shot + read noise in linear space."""
    B = np.clip(B_lin, 0.0, 1.0)

    shot_std = np.sqrt(shot * B)
    shot_noise = rng.normal(0.0, shot_std, size=B.shape)

    read_noise = rng.normal(0.0, read, size=B.shape)

    B_noisy = B + shot_noise + read_noise
    B_noisy = np.clip(B_noisy, 0.0, 1.0)

    return B_noisy


def load_rgb(path):
    """PNG -> float32 (H, W, 3) in [0, 1], RGB (PIL, not cv2)."""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0



def synthesize_frame(img, Z, v, omega, T, N=64, gain=1.0, seed=0):
    """
    img: (H, W, 3) sRGB, Z: (H, W) depth.
    Returns (blurry sRGB (H, W, 3), max blur extent in px).
    """
    linear = srgb_to_linear(img) * gain

    Z = np.clip(Z, 0.05, DEPTH_CLAMP)
    d = displacement_fields(Z, v, omega, T, N)

    grids = to_sampling_grid(d)

    linear_torch = torch.from_numpy(
        linear.transpose(2, 0, 1).astype(np.float32)
    )

    B_lin = blur_linear(linear_torch, grids)

    B_lin = saturate_and_noise(
        B_lin.numpy(),
        np.random.default_rng(seed)
    )

    B_srgb = linear_to_srgb(B_lin)
    B_srgb = B_srgb.transpose(1, 2, 0).astype(np.float32)

    blur_extent = np.nanmax(np.linalg.norm(d, axis=-1))

    return B_srgb, blur_extent



# self-test: blur one frame at a few exposures
if __name__ == "__main__":
    import os
    from velocities import load_poses, ned_to_optical, velocities

    os.makedirs(OUT_DIR, exist_ok=True)

    T_opt = ned_to_optical(load_poses(f"{SEQ_DIR}/pose_left.txt"))
    v_all, w_all = velocities(T_opt)
    v, omega = v_all[TEST_FRAME], w_all[TEST_FRAME]
    print("v =", v.round(4), " omega =", omega.round(4))

    img = load_rgb(f"{SEQ_DIR}/image_left/{TEST_FRAME:06d}_left.png")
    Z = np.load(f"{SEQ_DIR}/depth_left/{TEST_FRAME:06d}_left_depth.npy")

    panels = [img]
    for T in [0.25, 0.5, 1.0]:
        B, extent = synthesize_frame(img, Z, v, omega, T)
        print(f"T = {T:4.2f} frames  ->  max blur extent {extent:6.1f} px")
        panels.append(B)

    strip = np.concatenate(panels, axis=1)
    Image.fromarray((strip * 255).round().astype(np.uint8)).save(
        f"{OUT_DIR}/blur_test_{TEST_FRAME:06d}.png")
    print("saved", f"{OUT_DIR}/blur_test_{TEST_FRAME:06d}.png",
          "(sharp | T=0.25 | T=0.5 | T=1.0)")