"""State affine normalization and independent wrist deltas relative to the observation."""

import numpy as np


def rotation_to_six(c):
    return np.concatenate([c[..., :, 0], c[..., :, 1]], axis=-1)


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm <= 1e-12) or not np.isfinite(norm).all():
        raise ValueError("Degenerate rotation column")
    return x / norm


def six_to_rotation(six):
    a = unit(six[..., :3])
    b = six[..., 3:]
    b = unit(b - np.sum(a * b, axis=-1, keepdims=True) * a)
    return np.stack((a, b, np.cross(a, b)), axis=-1)


VERSION = "absolute_wrist_eef6d_wuji_state_anglefirst_B_v1"
STATE_REPRESENTATION = "wuji_B_absolute58_v1"
STATE_DIM = 58

REPRESENTATION = "bimanual_wuji_joint58_observation_delta_B_v1"
ABSOLUTE_REPRESENTATION = "bimanual_wuji_joint58_absolute_B_v1"
STORAGE_FORMAT = "fused_left_camera_wuji_B_v1"
ROTATION_CONVENTION = "six_columns_R0_transpose_Rt_minus_identity"
ABSOLUTE_ROTATION_CONVENTION = "six_columns_absolute_camera_rotation"
IDENTITY_SIX = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])


def _pair(actions, anchor):
    actions, anchor = np.asarray(actions, dtype=np.float64), np.asarray(anchor, dtype=np.float64)
    if (
        actions.ndim < 2
        or actions.shape[-1] != 58
        or anchor.shape != actions.shape[:-2] + (58,)
        or not np.isfinite(actions).all()
        or not np.isfinite(anchor).all()
    ):
        raise ValueError("Expected finite actions [...,H,58] and anchor [...,58]")
    return (
        actions.reshape(*actions.shape[:-1], 2, 29),
        anchor.reshape(*anchor.shape[:-1], 2, 29)[..., None, :, :],
    )


def restore_absolute(delta, anchor):
    """Recover absolute58 independently at every timestep (no cumsum)."""
    d, b = _pair(delta, anchor)
    result = d + b
    relative = six_to_rotation(d[..., 3:9] + IDENTITY_SIX)
    result[..., 3:9] = rotation_to_six(six_to_rotation(b[..., 3:9]) @ relative)
    return result.reshape(*result.shape[:-2], 58)


class Joint58Normalizer:
    def __init__(self, stats, kind="action"):
        mode = stats.get("action_delta_mode")
        expected = (
            (REPRESENTATION, ROTATION_CONVENTION)
            if mode == "observation"
            else (ABSOLUTE_REPRESENTATION, ABSOLUTE_ROTATION_CONVENTION)
            if mode == "absolute"
            else (None, None)
        )
        if (
            stats.get("representation") != expected[0]
            or stats.get("state_representation") != STATE_REPRESENTATION
            or stats.get("source_action_version") != VERSION
            or stats.get("rotation_delta_convention") != expected[1]
            or stats.get("action_clipping") is not False
        ):
            raise ValueError("Joint58 normalization representation/convention mismatch")
        if kind not in ("state", "action"):
            raise ValueError("Unknown normalization kind")
        self.stats, self.kind, self.action_delta_mode = stats, kind, mode
        self.offset = np.asarray(stats[kind + "_offset"], dtype=np.float64)
        self.scale = np.asarray(stats[kind + "_scale"], dtype=np.float64)
        dim = 58 if kind == "action" else STATE_DIM
        if (
            self.offset.shape != (dim,)
            or self.scale.shape != (dim,)
            or not np.isfinite(self.offset).all()
            or not np.all(np.isfinite(self.scale) & (self.scale > 0))
        ):
            raise ValueError(f"Invalid {kind} normalization: expected {dim} dimensions")
        self.low, self.high = self.offset - self.scale, self.offset + self.scale

    def encode(self, values, mask=None):
        values = np.asarray(values, dtype=np.float64)
        if values.shape[-1:] != self.offset.shape or not np.isfinite(values).all():
            raise ValueError("Invalid values for joint58 normalization")
        result = (values - self.offset) / self.scale
        if mask is not None:
            if np.shape(mask) != values.shape:
                raise ValueError("Normalization mask shape mismatch")
            result = np.where(mask, result, 0.0)
        return result.astype(np.float32)

    def decode(self, values):
        values = np.asarray(values)
        if values.shape[-1:] != self.offset.shape:
            raise ValueError("Normalization decode dimension mismatch")
        return values * self.scale + self.offset


class StepwiseWristNormalizer:
    action_delta_mode = "observation_wrist_only"

    def __init__(self, stats, kind="action"):
        self.stats, self.kind = stats, kind
        baseline = dict(stats)
        spec = baseline.pop("wrist_stepwise")
        self.base = Joint58Normalizer(baseline, kind)
        self.offset, self.scale = self.base.offset, self.base.scale
        self.low, self.high = self.base.low, self.base.high
        self.wrist = np.asarray(list(range(9)) + list(range(29, 38)))
        xyz = np.asarray(spec["xyz_scale"], dtype=np.float64)
        rot = np.asarray(spec["rotation_scale"], dtype=np.float64)
        if xyz.shape != (32, 2, 3) or rot.shape != (32, 2):
            raise ValueError("Expected step-wise XYZ [32,2,3], rotation [32,2]")
        self.wrist_scale = np.concatenate(
            [xyz, np.repeat(rot[..., None], 6, axis=-1)], axis=-1
        ).reshape(32, 18)
        if not np.isfinite(self.wrist_scale).all() or (self.wrist_scale < 0.001).any():
            raise ValueError("Invalid wrist scales")
        self.clip = float(spec.get("clip", 2.0))
        if self.clip != 2.0:
            raise ValueError("Expected wrist clip +/-2")
        if spec["rotation_convention"] != "R0.T @ Rt":
            raise ValueError("Wrong relative rotation convention")

    def encode(self, values, mask=None, *, anchor=None):
        if self.kind == "state":
            return self.base.encode(values, mask)
        raise ValueError("Only observation encoding is supported")

    def decode(self, values):
        if self.kind == "state":
            return self.base.decode(values)
        values = np.asarray(values)
        if values.shape[-2:] != (32, 58):
            raise ValueError("Step-wise decode requires full 32-frame action chunk")
        result = self.base.decode(values)
        result[..., self.wrist] = values[..., self.wrist] * self.wrist_scale
        return result

    def restore(self, mixed, anchor):
        """Restore wrist only. Finger dimensions already are absolute joint angles."""
        anchor = np.broadcast_to(np.asarray(anchor), np.shape(mixed)[:-2] + (58,))
        result = restore_absolute(mixed, anchor)
        fingers = np.asarray(list(range(9, 29)) + list(range(38, 58)))
        result[..., fingers] = np.asarray(mixed)[..., fingers]
        return result

    def decode_absolute(self, values, anchor):
        return self.restore(self.decode(values), anchor)
