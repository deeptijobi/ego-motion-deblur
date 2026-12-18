"""
Camera velocities from TartanAir poses: v (m/frame) and omega (rad/frame) per
frame, in the optical camera frame (x right, y down, z forward).

python velocities.py
"""
import os
import numpy as np
from scipy.spatial.transform import Rotation

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data")
POSE_FILE = os.path.join(DATA_PATH, "office", "Hard", "P000", "pose_left.txt")

# optical -> NED axes, x_ned = M @ x_opt
# (NED x fwd = opt z, NED y right = opt x, NED z down = opt y)
M = np.array([[0.0, 0.0, 1.0],
              [1.0, 0.0, 0.0],
              [0.0, 1.0, 0.0]])


def load_poses(path):
    """TartanAir pose file -> (N, 4, 4) camera-to-world poses, NED.

    rows are tx ty tz qx qy qz qw (quat is xyzw, same as scipy)
    """
    poses = np.loadtxt(path)
    N = poses.shape[0]

    T = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
    T[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix()
    T[:, :3, 3] = poses[:, :3]

    return T


def ned_to_optical(T):
    """NED camera poses -> optical camera poses. R_opt = R_ned @ M, t unchanged."""
    M = np.array([
        [0., 0., 1.],
        [1., 0., 0.],
        [0., 1., 0.]
    ])

    T_opt = T.copy()
    T_opt[:, :3, :3] = T[:, :3, :3] @ M
    return T_opt


def velocities(T):
    """Central-difference v, omega in the camera frame, (N, 3) each.

    dT = inv(T[t-1]) @ T[t+1], v = trans(dT) / 2, omega = rotvec(dT) / 2.
    First and last rows are NaN.
    """
    N = T.shape[0]
    v = np.full((N, 3), np.nan, dtype=float)
    omega = np.full((N, 3), np.nan, dtype=float)

    if N < 3:
        return v, omega

    dT = np.linalg.inv(T[:-2]) @ T[2:]
    v[1:-1] = dT[:, :3, 3] / 2.0
    omega[1:-1] = Rotation.from_matrix(dT[:, :3, :3]).as_rotvec() / 2.0
    return v, omega


def report(v, omega):
    """Sanity check prints (for office/Hard/P000)."""
    valid = ~np.isnan(v).any(axis=1)
    v, omega = v[valid], omega[valid]

    v_norm = np.linalg.norm(v, axis=1)
    w_norm = np.linalg.norm(omega, axis=1)

    print(f"frames with velocities: {len(v)}")

    print("\n1. |v| percentiles 50/90/99 ")
    print("  ", np.percentile(v_norm, [50, 90, 99]).round(4))

    print("\n2. |omega| percentiles 50/90/99 ")
    print("  ", np.percentile(w_norm, [50, 90, 99]).round(4))

    print("\n3. mean unit direction of v ")
    print("  ", (v / v_norm[:, None]).mean(axis=0).round(3))

    print("\n4. mean |omega| per axis ")
    print("  ", np.abs(omega).mean(axis=0).round(4))


if __name__ == "__main__":
    T_ned = load_poses(POSE_FILE)
    print("poses:", T_ned.shape)
    T_opt = ned_to_optical(T_ned)
    v, omega = velocities(T_opt)

    report(v, omega)

