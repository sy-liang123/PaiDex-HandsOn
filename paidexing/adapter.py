"""Task and camera conventions for the local HandsOn evaluation."""

import json
from pathlib import Path

import numpy as np

from .geometry import transform52

TASKS = json.loads(Path(__file__).with_name("tasks.json").read_text())


def task_rule(task):
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}. See paidexing/tasks.json")
    return TASKS[task]


def rigid(matrix):
    t = np.asarray(matrix, dtype=np.float64)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1])
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
        or abs(np.linalg.det(t[:3, :3]) - 1) > 1e-5
    ):
        raise ValueError("Expected a rigid 4x4 transform")
    return t


def read_camera(path):
    main = json.loads(Path(path).read_text())["camera_readback"]["main"]
    if main["lens_errors"] or not 0 <= main["max_pose_error"] <= 1e-4:
        raise ValueError("Invalid main camera readback")
    return rigid(main["actual_opengl"]) @ np.diag([1, -1, -1, 1])


class EpisodeAdapter:
    """Construct once per episode with the first measured world-frame EEF52."""

    def __init__(self, task, initial_state, nominal, world_T_head_optical):
        self.rule = task_rule(task)
        self.initial = np.asarray(initial_state).copy()
        if self.initial.shape != (52,) or not np.isfinite(self.initial).all():
            raise ValueError("Expected finite initial EEF52")
        nominal = rigid(nominal)
        live = rigid(world_T_head_optical)
        self.to_server = nominal @ np.linalg.inv(live)
        self.from_server = live @ np.linalg.inv(nominal)

    def state(self, world_state):
        return transform52(world_state, self.to_server)

    def actions(self, server_actions):
        result = transform52(server_actions, self.from_server)
        for i, side in enumerate(("right", "left")):
            if side not in self.rule["active_sides"]:
                block = slice(26 * i, 26 * i + 26)
                result[:, block] = self.initial[block]
        if self.rule["hold_left_wrist"]:
            result[:, 26:32] = self.initial[26:32]
        return result
