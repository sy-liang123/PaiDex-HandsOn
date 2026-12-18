"""Connect an isolated HandsOn PhysX worker to the resident policy over localhost."""

import json
import os
import signal
import subprocess
import threading
from contextlib import contextmanager

from .scores import public_seed

REVISION = "7d1d93fdc201f7aab8eb40d81e2667b43b00651b"
IDENTITY = {
    "model": "PaiDexing",
    "checkpoint": "checkpoint-0065000",
    "step": 65000,
    "action_dim": 52,
    "model_horizon": 32,
    "execute_steps": 16,
    "flow_steps": 10,
    "coordinates": "world",
}


class Episode:
    def __init__(self, task, folder, nominal):
        self.task = task
        self.folder = folder
        self.nominal = nominal
        self.adapter = None
        self.index = -1
        self.last = None
        self.lock = threading.Lock()

    def predict(self, batcher, sample):
        from .adapter import EpisodeAdapter, read_camera

        with self.lock:
            if sample["task"] != self.task:
                raise ValueError("HTTP task mismatch")
            i = sample["request"]
            if (
                self.last is not None
                and i == self.index
                and sample["seed"] == self.last["request_seed"]
            ):
                return self.last
            if i != self.index + 1:
                raise ValueError("Out-of-order policy request")
            if self.adapter is None:
                live = read_camera(self.folder / "camera_initial_000.json")
                self.adapter = EpisodeAdapter(self.task, sample["state"], self.nominal, live)
            raw = batcher.submit(dict(sample, state=self.adapter.state(sample["state"])))
            world = self.adapter.actions(raw["actions"])
            self.last = dict(raw, actions=world.tolist())
            self.index = i
            return self.last


@contextmanager
def endpoint(batcher, episode):
    from .server import make_endpoint

    with make_endpoint(batcher, 0, IDENTITY["checkpoint"], episode) as http:
        thread = threading.Thread(target=http.serve_forever, args=(0.1,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}"
        finally:
            http.shutdown()
            thread.join()


def sim_env(repo, gpu):
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.update(
        PYTHONPATH=str(repo / "handson"),
        PYTHONNOUSERSITE="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=str(gpu),
        PYTHONUNBUFFERED="1",
    )
    return env


def command(python, task, candidate, folder, url):
    return [
        str(python),
        "-m",
        "handson.evaluation",
        "--physics-backend",
        "physx",
        "--task",
        task,
        "--seed",
        str(public_seed(task, candidate)),
        "--output",
        str(folder / "episode"),
        "--policy-url",
        url,
        "--policy-metadata",
        str(folder / "metadata.json"),
        "--action-horizon",
        "16",
        "--render-stride",
        "16",
        "--history-frames",
        "1",
        "--history-stride",
        "30",
    ]


def validate_checkout(repo, python):
    if not (repo / "handson/handson/evaluation/cli.py").is_file() or not python.is_file():
        raise ValueError("Supply the HandsOn repository root and simulator Python executable")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    if git("rev-parse", "HEAD") != REVISION or git(
        "status", "--porcelain", "--untracked-files=no", "--", "handson"
    ):
        raise ValueError(f"Use a clean HandsOn checkout at {REVISION}")
    check = """import shutil,sys,handson
from pathlib import Path
from handson.evaluation.leaderboard import public_seed
from handson.tasks import CONFIG_MAPPING
if not Path(handson.__file__).resolve().is_relative_to(Path.cwd() / 'handson'):
    raise RuntimeError('wrong simulator package')
if not shutil.which('ffmpeg'):raise RuntimeError('missing ffmpeg')
import json
for t,items in json.load(sys.stdin).items():
    if t not in CONFIG_MAPPING or any(public_seed(t,c)!=s for c,s in items):
        raise RuntimeError(t)
"""
    from .scores import plan

    pairs = {t: [(c, public_seed(t, c)) for c in cs] for t, cs in plan().items()}
    subprocess.run(
        [str(python), "-c", check],
        cwd=repo,
        env=sim_env(repo, ""),
        check=True,
        input=json.dumps(pairs),
        text=True,
    )


_children = set()


def terminate(children):
    import time

    groups = [p.pid for p in children if p.poll() is None]
    for sig in [signal.SIGTERM, signal.SIGKILL]:
        for group in groups:
            try:
                os.killpg(group, sig)
            except ProcessLookupError:
                pass
        if groups and sig == signal.SIGTERM:
            time.sleep(2)


def stop_children():
    terminate(tuple(_children))


def execute(cmd, repo, env, folder, timeout):
    with (folder / "launcher.log").open("xb") as log:
        child = subprocess.Popen(
            cmd,
            cwd=repo,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        _children.add(child)
        try:
            return child.wait(timeout=timeout)
        except BaseException:
            terminate([child])
            child.wait()
            raise
        finally:
            _children.discard(child)
