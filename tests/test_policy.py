import io
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from paidexing.adapter import TASKS, EpisodeAdapter, read_camera
from paidexing.geometry import decode, encode, restore_chunk, transform58
from paidexing.policy import prepare
from paidexing.server import make_server, unpack


def packet():
    return dict(
        state=np.arange(52, dtype=np.float32) / 100,
        seed=19,
        task="t03_cover_box",
        prompt="Cover the box.",
        **{
            v: np.full((16, 28, 3), i, dtype=np.uint8)
            for i, v in enumerate(["front", "wrist_left", "wrist_right"])
        },
    )


def test_geometry():
    s = packet()["state"]
    v = encode(s)
    np.testing.assert_allclose(v[:3], s[26:29])
    np.testing.assert_allclose(v[38:], s[6:26])
    np.testing.assert_allclose(decode(v), s, atol=1e-6)
    poses = np.stack([v] * 32)
    t = np.eye(4)
    t[:3, :3] = Rotation.from_rotvec([0.2, -0.5, 0.6]).as_matrix()
    t[:3, 3] = [0.2, -0.3, 0.7]
    np.testing.assert_allclose(
        transform58(transform58(poses, t), np.linalg.inv(t)), poses, atol=1e-6
    )


def test_idle_before_rotation_decode():
    class Dummy:
        def decode_absolute(self, y, anchor):
            return y.copy()

    s = packet()["state"]
    arr = np.stack([encode(s)] * 32)
    arr[:, :29] = 0
    out = restore_chunk(Dummy(), arr, encode(s), np.eye(4), ["right"], s)
    np.testing.assert_allclose(out, np.tile(s, (32, 1)), atol=1e-6)


def test_episode_reset(tmp_path):
    assert len(TASKS) == 41
    first = packet()["state"]
    t = np.eye(4)
    t[:3, 3] = [0.1, 0.2, 0.3]
    t[:3, :3] = Rotation.from_rotvec([0.5, 0.2, 0.1]).as_matrix()
    path = tmp_path / "camera.json"
    cam = {
        "actual_opengl": (t @ np.diag([1, -1, -1, 1])).tolist(),
        "lens_errors": [],
        "max_pose_error": 0.0,
    }
    path.write_text(json.dumps({"camera_readback": {"main": cam}}))
    live = read_camera(path)
    np.testing.assert_allclose(live, t)
    for start in (first, first + 0.2):
        ep = EpisodeAdapter("t03_cover_box", start, np.eye(4), live)
        current = first + 0.05
        out = ep.actions(np.stack([ep.state(current)] * 16))
        np.testing.assert_array_equal(out[:, 26:], np.tile(start[26:], (16, 1)))
        np.testing.assert_allclose(out[0, :26], current[:26], atol=1e-6)
    cam["lens_errors"] = ["bad"]
    path.write_text(json.dumps({"camera_readback": {"main": cam}}))
    with pytest.raises(ValueError):
        read_camera(path)


def test_input():
    p = packet()
    prepared = prepare(p)
    assert [im.size for im in prepared["images"]] == [(256, 256)] * 3
    assert [im.getpixel((0, 0))[0] for im in prepared["images"]] == [0, 1, 2]
    for change in [
        {"state": np.ones(58)},
        {"state": np.full(52, np.nan)},
        {"seed": -1},
        {"front": np.ones((1, 2, 3))},
        {"task": "unknown"},
        {"prompt": ""},
    ]:
        with pytest.raises(ValueError):
            prepare(dict(p, **change))
    body = io.BytesIO()
    np.savez(body, **dict(p, state=np.array([{}], dtype=object)))
    with pytest.raises(ValueError):
        unpack(body.getvalue())


def test_http():
    class Fake:
        def predict_prepared(self, samples):
            return np.stack([np.full((32, 52), s["seed"]) for s in samples])

    with make_server(Fake(), 0, "checkpoint-0065000") as srv:
        worker = threading.Thread(target=srv.serve_forever, daemon=True)
        worker.start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = f"http://127.0.0.1:{srv.server_port}"
        try:
            with opener.open(url, timeout=5) as res:
                assert json.load(res)["execute_steps"] == 16
            with pytest.raises(urllib.error.HTTPError) as err:
                opener.open(url, b"bad", timeout=5)
            assert err.value.code == 400
            body = io.BytesIO()
            np.savez(body, **packet())
            with opener.open(url, body.getvalue(), timeout=5) as res:
                result = json.load(res)
            np.testing.assert_array_equal(result["actions"], np.full((16, 52), 19))
        finally:
            srv.shutdown()
            worker.join()
