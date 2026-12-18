import io
import json
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from paidex import evaluate as run
from paidex.handson import IDENTITY, Episode, command, endpoint
from paidex.scores import plan, public_seed, summarize

TASK = "t03_cover_box"


def test_plan_and_denom():
    tasks = plan()
    assert len(tasks) == 41 and public_seed(TASK, 0) == 232368017
    rows = [
        dict(task=t, candidate=c, seed=public_seed(t, c), success=c % 2 == 0)
        for t, cs in tasks.items()
        for c in cs
    ]
    report = summarize(rows, tasks)
    assert report["overall66_percent"] == round(report["successes"] / 66, 2)
    assert "overall66_percent" not in summarize(rows[:-1], tasks)
    with pytest.raises(ValueError):
        summarize(rows + [rows[0]], tasks)
    with pytest.raises(ValueError):
        summarize([dict(rows[0], seed=1)], tasks)


def test_native_arguments(tmp_path):
    cmd = command(Path("sim-python"), TASK, 0, tmp_path, "http://127.0.0.1:1")
    assert cmd[:3] == ["sim-python", "-m", "handson.evaluation"]
    assert cmd[cmd.index("--seed") + 1] == "232368017"
    for option in ("--render-stride", "--action-horizon"):
        assert cmd[cmd.index(option) + 1] == "16"
    assert "--diagnostic-steps" not in cmd and "--max-policy-steps" not in cmd


def test_adapter_http(tmp_path):
    live = np.eye(4)
    live[:3, 3] = [0.2, -0.1, 1.0]
    main = dict(
        actual_opengl=(live @ np.diag([1, -1, -1, 1])).tolist(), lens_errors=[], max_pose_error=0
    )
    run.save(tmp_path / "camera_initial_000.json", {"camera_readback": {"main": main}})

    class Echo:
        def submit(self, sample):
            return dict(
                actions=np.tile(sample["state"], (16, 1)).tolist(), request_seed=sample["seed"]
            )

    episode = Episode(TASK, tmp_path, np.eye(4))
    p = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with endpoint(Echo(), episode) as url:
        with p.open(url, timeout=3) as f:
            meta = json.load(f)
        assert all(meta[k] == v for k, v in IDENTITY.items())
        for i in (0, 1, 1):
            buf = io.BytesIO()
            im = np.zeros((4, 4, 3), dtype=np.uint8)
            state = np.full(52, 0.1 + i * 0.05, dtype=np.float32)
            np.savez(
                buf,
                state=state,
                front=im,
                wrist_left=im,
                wrist_right=im,
                prompt="cover",
                task=TASK,
                request=i,
                seed=10 + i,
            )
            with p.open(url, buf.getvalue(), timeout=3) as f:
                result = np.array(json.load(f)["actions"])
            assert result.shape == (16, 52)
            np.testing.assert_allclose(result[:, :26], state[0], atol=1e-6)
            np.testing.assert_allclose(result[:, 26:], 0.1, atol=1e-6)


def finished(root, c):
    ep = root / f"{c:03d}/attempt_0000/episode"
    p = ep / "policy_000"
    p.mkdir(parents=True)
    (p / "steps.jsonl").write_text("{}\n")
    views = {v: dict(frames=2, exit_code=0) for v in ["main", "wrist_left", "wrist_right"]}
    for v in views:
        (p / (v + ".mp4")).write_bytes(b"fixture")
    run.save(
        ep / "RESULT.json",
        dict(
            task=TASK,
            seed=public_seed(TASK, c),
            success=False,
            steps=1,
            diagnostic_only=False,
            complete_evaluation_episode=True,
            frame_steps=[0, 1],
            videos=views,
            policy_metadata=IDENTITY,
        ),
    )
    return ep


def test_resume_and_resets(tmp_path, monkeypatch):
    root = tmp_path / "trials" / TASK
    rejected = root / "000/attempt_0000/episode"
    rejected.mkdir(parents=True)
    run.save(rejected / "ERROR.json", dict(error="RecordingOriginStabilityError('drift')"))
    ep = finished(root, 1)
    run.save(tmp_path / "run.json", dict(mode="ordered", limit=1, tasks=[TASK]))
    r = run.report_run(tmp_path)
    assert r["complete"] and r["successes"] == 0 and r["issues"][0]["status"] == "reset_rejected"
    monkeypatch.setattr(run, "launch_one", lambda *a: pytest.fail("Repeated finished episode"))
    run.run_task(
        SimpleNamespace(limit=1, output=tmp_path), "0", TASK, [0, 1], None, None
    )
    run.save(tmp_path / "run.json", dict(mode="fixed", limit=1, tasks=[TASK]))
    assert not run.report_run(tmp_path)["complete"]
    (rejected / "RECORDING_ORIGIN.json").touch()
    assert run.check_episode(rejected.parent, TASK, 0)[0] == "error"
    (ep / "policy_000/wrist_left.mp4").unlink()
    with pytest.raises(OSError):
        run.check_episode(ep.parent, TASK, 1)


def test_error_never_creates_another_attempt(tmp_path, monkeypatch):
    base = tmp_path / "trials" / TASK / "000"
    (base / "attempt_0000").mkdir(parents=True)
    monkeypatch.setattr(run, "launch_one", lambda *a: pytest.fail("Duplicate attempt"))
    run.run_task(SimpleNamespace(limit=1, output=tmp_path), "0", TASK, [0], None, None)
    assert run.existing(base, TASK, 0) == ("error", None)
    (base / "attempt_0001").mkdir()
    with pytest.raises(ValueError, match="single attempt"):
        run.existing(base, TASK, 0)
