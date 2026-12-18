"""
Blur operator A (torch) + unrolled deblurring network. The NAFNet baselines are built here too.

A(x) = mean of x warped to N = 8 sub-exposure poses, constant velocity, no noise.

Unrolled net, x_0 = y, K steps with one shared NAFNet D:
    x = x - alpha_k * A^T(A(x) - y) / A^T(1)
    x = D(x)
Dividing by A^T(1) (SART-style) is needed because border padding piles up to ~40 at the
edge pixels; without it the step blows up at the borders (NaN in fp16).

Shapes: x, y (B, 3, h, w) linear; Z (B, h, w) depth in m; v, omega (B, 3); T (B,);
K (B, 3, 3) crop intrinsics; grids (B, N, h, w, 2).

Run:  python model.py     (operator vs blur.py, adjoint, forward/backward)
"""
import csv
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from nafnet import NAFNet

N_SUB = 8


# geometry
def rodrigues(rotvec):
    """Axis-angle (B, 3) -> rotation matrices (B, 3, 3), same as scipy from_rotvec."""
    theta = rotvec.norm(dim=1, keepdim=True)  # (B, 1)
    k = rotvec / theta.clamp_min(1e-12)
    kx, ky, kz = k.unbind(dim=1)
    zero = torch.zeros_like(kx)
    Kx = torch.stack([zero, -kz, ky,
                      kz, zero, -kx,
                      -ky, kx, zero], dim=1).reshape(-1, 3, 3)
    s = torch.sin(theta)[..., None]
    c = (1 - torch.cos(theta))[..., None]
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device)
    return eye + s * Kx + c * (Kx @ Kx)


def crop_K(K, x0, y0):
    """Intrinsics of a crop with top-left corner (x0, y0)."""
    K = K.clone()
    K[..., 0, 2] -= x0
    K[..., 1, 2] -= y0
    return K


def displacement_grids(Z, v, omega, T, K, N=N_SUB):
    """
    Torch version of blur.displacement_fields + blur.to_sampling_grid.
    Points behind the camera get 2.0 (outside the image). Returns (B, N, h, w, 2) float32.
    """
    B, h, w = Z.shape
    dev, dt = Z.device, Z.dtype

    vv, uu = torch.meshgrid(torch.arange(h, device=dev, dtype=dt),
                            torch.arange(w, device=dev, dtype=dt), indexing="ij")
    p_h = torch.stack([uu, vv, torch.ones_like(uu)], dim=-1)  # (h, w, 3)
    rays = torch.einsum("bij,hwj->bhwi", torch.linalg.inv(K), p_h)
    X = rays * Z[..., None]  # (B, h, w, 3)

    taus = torch.linspace(-0.5, 0.5, N, device=dev, dtype=dt)[None] * T[:, None]  # (B, N)
    R = rodrigues((taus[..., None] * omega[:, None]).reshape(-1, 3)).reshape(B, N, 3, 3)
    t = taus[..., None] * v[:, None]  # (B, N, 3)

    # same convention as flow_test.transform_points
    Xt = torch.einsum("bnhwi,bnij->bnhwj", X[:, None] - t[:, :, None, None], R)
    q = torch.einsum("bij,bnhwj->bnhwi", K, Xt)
    z = q[..., 2:3]
    uv = q[..., :2] / torch.where(z > 1e-6, z, torch.full_like(z, float("nan")))

    # backward warp, normalised for align_corners=True
    p = p_h[..., :2]
    src = p - (uv - p)
    grid = torch.stack([2 * src[..., 0] / (w - 1) - 1,
                        2 * src[..., 1] / (h - 1) - 1], dim=-1)
    return torch.nan_to_num(grid, nan=2.0).float()


# operator A and its adjoint
def apply_A(x, grids):
    """Warp x with each grid and average (same grid_sample settings as blur.blur_linear)."""
    B, N, h, w, _ = grids.shape
    C = x.shape[1]
    xb = x[:, None].expand(B, N, C, h, w).reshape(B * N, C, h, w)
    warped = F.grid_sample(xb, grids.reshape(B * N, h, w, 2), mode="bilinear",
                           padding_mode="border", align_corners=True)
    return warped.reshape(B, N, C, h, w).mean(dim=1)


def apply_AT(y, grids):
    """A^T y via autograd: grad of <A(z), y> wrt z."""
    with torch.enable_grad():
        z = torch.zeros_like(y, requires_grad=True)
        (g,) = torch.autograd.grad(apply_A(z, grids), z, grad_outputs=y)
    return g


class AdjointFn(torch.autograd.Function):
    """A^T with backward = A, so we never need a second derivative through grid_sample."""

    @staticmethod
    def forward(ctx, y, grids):
        ctx.save_for_backward(grids)
        return apply_AT(y, grids)

    @staticmethod
    def backward(ctx, g):
        (grids,) = ctx.saved_tensors
        return apply_A(g, grids), None


class BlurOperator:
    """
    Grids and A^T(1) for one batch, reused in every unrolled step.
    Kept in fp32: fp16 sampling coordinates gave NaNs.
    """

    def __init__(self, Z, v, omega, T, K, N=N_SUB):
        with torch.no_grad():
            self.grids = displacement_grids(Z.float(), v.float(), omega.float(),
                                            T.float(), K.float(), N)
            # ~1 inside, large at the borders
            ones = torch.ones(Z.shape[0], 1, *Z.shape[1:], device=Z.device)
            self.colsum = apply_AT(ones, self.grids).clamp_min(1e-3)

    def A(self, x):
        return apply_A(x.float(), self.grids)

    def AT(self, y):
        return AdjointFn.apply(y.float(), self.grids)


# unrolled network
NAFNET_2M = dict(img_channel=3, width=16, middle_blk_num=2,
                 enc_blk_nums=[1, 1, 2, 4], dec_blk_nums=[1, 1, 1, 1])  # 1.99M params


def nafnet_cfg(width=16):
    """width 16 -> 1.99M, 32 -> 7.9M, 64 -> ~31M params."""
    return dict(NAFNET_2M, width=width)


class UnrolledDeblur(nn.Module):
    """
    n_steps data + denoiser steps, one shared NAFNet.
    alpha_k = softplus(alpha_raw_k); data step is stable for 0 < alpha < 2 so start at 1.
    """

    def __init__(self, n_steps=5, alpha_init=1.0, use_checkpoint=True, width=16):
        super().__init__()
        self.denoiser = NAFNet(**nafnet_cfg(width))
        alpha_raw = math.log(math.expm1(alpha_init))  # inverse softplus
        self.alpha_raw = nn.Parameter(torch.full((n_steps,), alpha_raw))
        self.n_steps = n_steps
        self.use_checkpoint = use_checkpoint

    def alphas(self):
        return F.softplus(self.alpha_raw)

    def step(self, x, y, op, k):
        x = x.float()
        x = x - self.alphas()[k] * op.AT(op.A(x) - y.float()) / op.colsum
        return self.denoiser(x)

    def forward(self, y, op):
        """y: blurry image, linear light. op: BlurOperator for this batch."""
        x = y
        for k in range(self.n_steps):
            if self.use_checkpoint and self.training:
                # saves memory: only about one step is stored
                x = checkpoint(self.step, x, y, op, k, use_reentrant=False)
            else:
                x = self.step(x, y, op, k)
        return x


MOTION_SCALE = 16.0  # px


def motion_field(Z, v, omega, T, K):
    """
    (du, dv) at tau = -T/2 and +T/2, as (B, 4, h, w) divided by MOTION_SCALE.
    Input for nafnet_motion. Pixels that leave the camera get 0.
    """
    B, h, w = Z.shape
    grids = displacement_grids(Z.float(), v.float(), omega.float(), T.float(), K.float(), N=2)
    src = torch.stack([(grids[..., 0] + 1) * (w - 1) / 2,
                       (grids[..., 1] + 1) * (h - 1) / 2], dim=-1)  # (B, 2, h, w, 2)
    vv, uu = torch.meshgrid(torch.arange(h, device=Z.device, dtype=torch.float32),
                            torch.arange(w, device=Z.device, dtype=torch.float32), indexing="ij")
    disp = torch.stack([uu, vv], dim=-1) - src
    invalid = (grids == 2.0).all(-1, keepdim=True)  # marker from nan_to_num
    disp = torch.where(invalid, torch.zeros_like(disp), disp)
    return (disp.permute(0, 1, 4, 2, 3).reshape(B, 4, h, w) / MOTION_SCALE).float()


class NAFNetMotion(NAFNet):
    """NAFNet with the motion field as 4 extra input channels; residual adds the image only."""

    def __init__(self, width=16, motion_channels=4):
        super().__init__(**nafnet_cfg(width))
        self.intro = nn.Conv2d(3 + motion_channels, width, kernel_size=3, padding=1, bias=True)

    def forward(self, img, motion):
        B, C, H, W = img.shape
        inp = self.check_image_size(img)
        x = self.intro(self.check_image_size(torch.cat([img, motion.to(img.dtype)], dim=1)))
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)
        x = self.middle_blks(x)
        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = decoder(up(x) + enc_skip)
        x = self.ending(x) + inp
        return x[:, :, :H, :W]


class UnrolledDeblurMotion(UnrolledDeblur):
    """Unrolled net whose denoiser is a NAFNetMotion. Needs op.motion set per batch."""

    def __init__(self, n_steps=5, alpha_init=1.0, use_checkpoint=True, width=16):
        super().__init__(n_steps, alpha_init, use_checkpoint, width)
        self.denoiser = NAFNetMotion(width=width)

    def step(self, x, y, op, k):
        x = x.float()
        x = x - self.alphas()[k] * op.AT(op.A(x) - y.float()) / op.colsum
        return self.denoiser(x, op.motion)


MODELS = ("ours", "nafnet", "nafnet_motion", "ours_motion")


def build_model(name, width=16, n_steps=5):
    """ours / ours_motion: model(y, op), y linear. nafnet: model(y), nafnet_motion: model(y, motion), sRGB."""
    if name == "ours":
        return UnrolledDeblur(n_steps=n_steps, width=width)
    if name == "nafnet":
        return NAFNet(**nafnet_cfg(width))
    if name == "nafnet_motion":
        return NAFNetMotion(width=width)
    if name == "ours_motion":
        return UnrolledDeblurMotion(n_steps=n_steps, width=width)
    raise ValueError(f"unknown model {name!r}")


# checks
def test_adjoint(op, shape):
    """<A u, w> should equal <u, A^T w>."""
    u = torch.randn(shape, device=op.grids.device)
    w = torch.randn(shape, device=op.grids.device)
    lhs = (op.A(u) * w).sum().item()
    rhs = (u * op.AT(w)).sum().item()
    rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0)
    print(f"adjoint:   <Au,w> = {lhs:.6f}   <u,ATw> = {rhs:.6f}   relative error {rel:.1e}")
    assert rel < 1e-4, "adjoint test failed"


def test_against_blur_py(meta_path, sharp_path, device):
    """Compare torch A with blur.py on a real sample, and check crop_K on a crop."""
    import blur

    m = np.load(meta_path)
    Z = m["depth"].astype(np.float32)
    v, omega, T = m["v"], m["omega"], float(m["T"])
    x_np = blur.srgb_to_linear(blur.load_rgb(sharp_path)).transpose(2, 0, 1).astype(np.float32)

    # numpy reference, float64 geometry
    grids_np = blur.to_sampling_grid(blur.displacement_fields(Z, v, omega, T, N_SUB))
    ref = blur.blur_linear(torch.from_numpy(x_np.copy()), grids_np).numpy()

    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)[None]
    x = t(x_np)
    op = BlurOperator(t(Z), t(v), t(omega), t(T), t(m["K"]), N_SUB)
    out = op.A(x)
    err = np.abs(out[0].cpu().numpy() - ref).max()
    print(f"blur.py:   full frame max difference {err:.1e}   (blur up to {float(m['extent_max']):.1f} px)")
    assert err < 1e-4, "torch A does not match blur.py"

    # 256x256 crop with its own K
    x0, y0, c, margin = 200, 120, 256, 64  # margin has to be bigger than the blur
    Kc = crop_K(t(m["K"]), x0, y0)
    op_c = BlurOperator(t(Z[y0:y0 + c, x0:x0 + c]), t(v), t(omega), t(T), Kc, N_SUB)
    out_c = op_c.A(x[..., y0:y0 + c, x0:x0 + c])
    inner = (slice(None), slice(None), slice(margin, c - margin), slice(margin, c - margin))
    err_c = (out_c[inner] - out[..., y0:y0 + c, x0:x0 + c][inner]).abs().max().item()
    print(f"crop K:    crop vs full frame max difference {err_c:.1e}")
    assert err_c < 1e-4, "crop_K is wrong"
    return op


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SYNTH_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "synth")

    # operator vs blur.py on the first val sample
    with open(os.path.join(SYNTH_ROOT, "val", "index.csv"), newline="") as fh:
        row = next(csv.DictReader(fh))
    op = test_against_blur_py(os.path.join(SYNTH_ROOT, row["meta"]),
                              os.path.join(SYNTH_ROOT, row["sharp"]), device)

    test_adjoint(op, (1, 3, 480, 640))

    # all models: forward + backward on a 256x256 batch
    B, h = 2, 256
    op_Z = torch.full((B, h, h), 3.0, device=device)
    op_v = torch.tensor([[0.1, 0.0, 0.05], [0.0, 0.05, 0.1]], device=device)
    op_w = torch.tensor([[0.0, 0.01, 0.0], [0.005, 0.0, 0.002]], device=device)
    op_T = torch.full((B,), 0.2, device=device)
    op_K = crop_K(torch.tensor([[320.0, 0, 320], [0, 320, 240], [0, 0, 1]],
                               device=device), 192, 112).expand(B, 3, 3)
    op = BlurOperator(op_Z, op_v, op_w, op_T, op_K)
    motion = motion_field(op_Z, op_v, op_w, op_T, op_K)
    for name in MODELS:
        model = build_model(name).to(device).train()
        y = torch.rand(B, 3, h, h, device=device)
        op.motion = motion  # only the hybrid uses it
        out = (model(y, op) if name in ("ours", "ours_motion") else
               model(y, motion) if name == "nafnet_motion" else model(y))
        out.mean().backward()
        n = sum(p.numel() for p in model.parameters())
        print(f"{name:7s}    {n / 1e6:.3f}M params, output {tuple(out.shape)}, backward ok")
    print("all checks passed")
