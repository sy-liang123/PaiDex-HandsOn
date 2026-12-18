"""Right-first EEF52 in simulation world <-> left-first 6D world rotations."""

import numpy as np
from scipy.spatial.transform import Rotation

REP = "handson_observation_wrist_relative_absolute_fingers58"


def encode(x):
    x = np.asarray(x)
    if x.shape[-1] != 52 or not np.isfinite(x).all():
        raise ValueError("Expected finite EEF52")
    s = x.reshape(*x.shape[:-1], 2, 26)[..., ::-1, :]
    m = Rotation.from_rotvec(s[..., 3:6].reshape(-1, 3)).as_matrix().reshape(*s.shape[:-1], 3, 3)
    return (
        np.concatenate((s[..., :3], m[..., 0], m[..., 1], s[..., 6:]), -1)
        .reshape(*x.shape[:-1], 58)
        .astype("f")
    )


def decode(x):
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] != 58 or not np.isfinite(x).all():
        raise ValueError("Expected finite model action")
    s = x.reshape(*x.shape[:-1], 2, 29)[..., ::-1, :]

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)

    a = unit(s[..., 3:6])
    b = unit(s[..., 6:9] - (s[..., 6:9] * a).sum(-1, keepdims=True) * a)
    if (np.linalg.norm(a, axis=-1) < 0.99).any() or (np.linalg.norm(b, axis=-1) < 0.99).any():
        raise ValueError("Degenerate predicted palm rotation")
    mat = np.stack((a, b, np.cross(a, b)), -1)
    rv = Rotation.from_matrix(mat.reshape(-1, 3, 3)).as_rotvec().reshape(*s.shape[:-1], 3)
    return np.concatenate((s[..., :3], rv, s[..., 9:]), -1).reshape(*x.shape[:-1], 52).astype("f")


def transform58(x, T):
    x = np.asarray(x)
    s = x.reshape(*x.shape[:-1], 2, 29)
    v = s.copy()
    for k in (0, 3, 6):
        v[..., k : k + 3] = s[..., k : k + 3] @ T[:3, :3].T
    v[..., :3] += T[:3, 3]
    return v.reshape(x.shape).astype("f")


def transform52(v, T):
    a = np.asarray(v)
    if a.shape[-1:] != (52,) or not np.all(np.isfinite(a)):
        raise ValueError("Expected finite EEF52")
    h = a.astype("float64").reshape(*a.shape[:-1], 2, 26)
    out = h.copy()
    out[..., :3] = h[..., :3] @ T[:3, :3].T + T[:3, 3]
    rot = Rotation.from_matrix(T[:3, :3]) * Rotation.from_rotvec(h[..., 3:6].reshape(-1, 3))
    out[..., 3:6] = rot.as_rotvec().reshape(h[..., 3:6].shape)
    return out.reshape(a.shape).astype(np.float32)


def restore_chunk(norm, y, anchor, T, active_sides, initial):
    active = set(active_sides)
    if not active or not active <= {"left", "right"}:
        raise ValueError("Explicit valid episode sides required")
    abs58 = norm.decode_absolute(y, anchor)
    # Fill unsupervised slots before conversion of rotations, including fingers.
    hold = transform58(encode(initial), np.linalg.inv(T))
    for i, k in enumerate(("left", "right")):
        if k not in active:
            abs58[:, 29 * i : 29 * i + 29] = hold[29 * i : 29 * i + 29]
    out = decode(transform58(abs58, T))
    for i, k in enumerate(("right", "left")):
        if k not in active:
            out[:, 26 * i : 26 * i + 26] = initial[26 * i : 26 * i + 26]
    return out
