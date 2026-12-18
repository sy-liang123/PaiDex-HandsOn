"""Run the 41-task local HandsOn comparison or recompute an existing archive."""

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing as mp
import os
import signal
import sys
import time
from pathlib import Path

from .handson import (
    IDENTITY,
    REVISION,
    Episode,
    command,
    endpoint,
    execute,
    sim_env,
    validate_checkout,
)
from .scores import PLAN_DIGEST, REFERENCE, TASKS, plan, public_seed, reference, show, summarize


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_episode(folder, t, c):
    """A finished policy failure is a score. An invalid recording is an error."""
    ep = folder / "episode"
    target = ep / "RESULT.json"
    if not target.exists():
        error = ep / "ERROR.json"
        if (
            error.exists()
            and str(read(error).get("error", "")).startswith("RecordingOriginStabilityError(")
            and not (ep / "RECORDING_ORIGIN.json").exists()
            and not (ep / "policy_000/steps.jsonl").exists()
        ):
            return "reset_rejected", None
        return "error", None
    receipt = folder / "local_attempt.json"
    if receipt.exists() and read(receipt).get("returncode") not in (None, 0):
        raise ValueError(f"Nonzero exit with result. Inspect {folder}")
    r = read(target)
    if (
        (ep / "ERROR.json").exists()
        or r["task"] != t
        or r["seed"] != public_seed(t, c)
        or r.get("complete_evaluation_episode") is not True
        or r.get("diagnostic_only") is not False
        or type(r.get("success")) is not bool
        or type(r.get("steps")) is not int
        or r["steps"] <= 0
        or any(r["policy_metadata"].get(k) != v for k, v in IDENTITY.items())
    ):
        raise ValueError(f"Invalid episode outcome: {target}")
    p = ep / "policy_000"
    if len(r["frame_steps"]) < 1 or set(r["videos"]) != {"main", "wrist_left", "wrist_right"}:
        raise ValueError(f"Missing views: {target}")
    for v, meta in r["videos"].items():
        if (
            meta["exit_code"] != 0
            or meta["frames"] != len(r["frame_steps"])
            or not (p / f"{v}.mp4").stat().st_size
        ):
            raise ValueError(f"Invalid video: {p}/{v}")
    with (p / "steps.jsonl").open("rb") as f:
        if sum(1 for _ in f) != r["steps"]:
            raise ValueError(f"Incomplete trace: {p}")
    return "scored", dict(
        task=t,
        candidate=c,
        seed=r["seed"],
        success=r["success"],
        steps=r["steps"],
        result_sha256=digest(target),
        status="scored",
    )


def existing(base, t, c):
    # Keep all attempts, never replace a finished outcome on resume.
    folders = sorted(base.glob("attempt_*"))
    for f in folders:
        status, row = check_episode(f, t, c)
        if status != "error":
            return status, row
    return ("error" if folders else "pending"), None


def launch_one(args, gpu, t, c, base, batcher, nominal):
    folder = base / f"attempt_{len(list(base.glob('attempt_*'))):04d}"
    folder.mkdir(parents=True)
    save(folder / "metadata.json", IDENTITY)
    episode = Episode(t, folder / "episode", nominal)
    receipt = dict(
        task=t, candidate=c, seed=public_seed(t, c), gpu=gpu, started=time.time(), status="starting"
    )
    record = folder / "local_attempt.json"
    save(record, receipt)
    try:
        with endpoint(batcher, episode) as url:
            cmd = command(args.sim_python, t, c, folder, url)
            receipt["command"] = cmd
            rc = execute(cmd, args.handson, sim_env(args.handson, gpu), folder, args.timeout)
        receipt["returncode"] = rc
        status, row = check_episode(folder, t, c)
        receipt.update(status=status, returncode=rc, requests=episode.index + 1)
        if row is not None:
            receipt["result"] = row
        if rc and status == "scored":
            raise RuntimeError(f"Simulator exited {rc} after writing result. Review {folder}")
        return status, row
    except BaseException as exc:
        receipt.update(status="error", exception=str(exc))
        raise
    finally:
        receipt["finished"] = time.time()
        save(record, receipt)


def run_task(args, gpu, t, candidates, batcher, nominal):
    accepted = 0
    for c in candidates:
        base = args.output / "trials" / t / f"{c:03d}"
        try:
            status, row = existing(base, t, c)
            if status == "pending" or (status == "error" and args.retry_errors):
                status, row = launch_one(args, gpu, t, c, base, batcher, nominal)
                print(gpu, t, c, status, row["success"] if row else "-", flush=True)
            if status == "scored":
                accepted += 1
                if accepted == args.limit:
                    return
            elif status == "error":
                print(f"Blocked {base}. Review logs before --retry-errors.", file=sys.stderr)
                return
        except Exception as exc:
            print(f"Blocked {base}: {exc}", file=sys.stderr, flush=True)
            return


def worker(args, gpu, queue):
    # SIGINT is handled by the controller. Stop the simulator process groups on SIGTERM.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    def stop(*_):
        from .handson import stop_children

        stop_children()
        os._exit(143)

    signal.signal(signal.SIGTERM, stop)
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    from .policy import Policy
    from .server import Batcher

    policy = Policy(args.checkpoint, args.qwen_dir)
    batcher = Batcher(policy)

    def consume():
        while True:
            item = queue.get()
            if item is None:
                return
            t, cs = item
            run_task(args, gpu, t, cs, batcher, policy.nominal)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.slots) as pool:
        jobs = [pool.submit(consume) for _ in range(args.slots)]
        for job in jobs:
            job.result()


def dispatch(args, work):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    for task in work.items():
        q.put(task)
    children = []
    for _ in range(len(args.gpus) * args.slots):
        q.put(None)
    try:
        for gpu in args.gpus:
            child = ctx.Process(target=worker, args=(args, gpu, q))
            child.start()
            children.append(child)
        for child in children:
            child.join()
        if any(p.exitcode != 0 for p in children):
            raise RuntimeError("A policy process exited with an error")
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
        for child in children:
            child.join()
        q.cancel_join_thread()
        q.close()


def selections(tasks, limit, mode):
    archived = plan()
    return {t: archived[t][:limit] if mode == "fixed" else list(range(200)) for t in tasks}


def report_run(root):
    spec = read(root / "run.json")
    limit = spec["limit"]
    rows = []
    issues = []
    expected = {}
    for t, cs in selections(spec["tasks"], limit, spec["mode"]).items():
        required = []
        for c in cs:
            try:
                status, row = existing(root / "trials" / t / f"{c:03d}", t, c)
            except Exception as exc:
                status, row = "invalid", None
                print(str(exc), file=sys.stderr)
            if status == "reset_rejected" and spec["mode"] == "ordered":
                issues.append(dict(task=t, candidate=c, status=status, seed=public_seed(t, c)))
                continue
            required.append(c)
            if row:
                rows.append(row)
            elif status != "pending":
                issues.append(dict(task=t, candidate=c, status=status, seed=public_seed(t, c)))
            if len(required) == limit:
                break
        # Exhausting all 200 candidates must never create a smaller denominator.
        expected[t] = required + [None] * (limit - len(required))
    report = summarize(rows, expected)
    report.update(mode=spec["mode"], issues=issues)
    out = root / "results.jsonl"
    tmp = root / "results.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(out)
    save(root / "summary.json", report)
    show(report)
    return report


def parse_gpus(text):
    g = text.split(",")
    if len(set(g)) != len(g) or not all(i.isdecimal() and str(int(i)) == i for i in g):
        raise argparse.ArgumentTypeError("Use distinct GPU indices, e.g. 0,1")
    return g


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("plan", help="Validate the 41 x 100 manifest without a GPU")
    score = sub.add_parser("score", help="Recompute the local release scores")
    score.add_argument(
        "results",
        type=Path,
        nargs="?",
        help="Local results.jsonl; omit to fetch only this file from the Hub",
    )
    score.add_argument("--revision", default="main")
    score.add_argument("--json", type=Path)
    report = sub.add_parser("report", help="Rescan a stopped evaluation")
    report.add_argument("--output", type=Path, required=True)
    for name in ("check", "run"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--handson", type=Path, required=True)
        cmd.add_argument("--sim-python", type=Path, required=True)
        if name == "check":
            continue
        cmd.add_argument(
            "--checkpoint", type=Path, default=Path("assets/weights/checkpoint-0065000")
        )
        cmd.add_argument("--qwen-dir", type=Path, default=Path("assets/qwen"))
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--gpus", type=parse_gpus, default="0")
        cmd.add_argument("--slots", type=int, choices=range(1, 6), default=1)
        cmd.add_argument("--mode", choices=["fixed", "ordered"], default="fixed")
        cmd.add_argument("--task", choices=TASKS)
        cmd.add_argument("--limit", type=int, default=100, help="Episodes per task, 1 to 100")
        cmd.add_argument("--timeout", type=int, default=14400, help="Seconds per episode")
        cmd.add_argument("--retry-errors", action="store_true")
    return p


def main():
    args = parser().parse_args()
    if args.action == "run":

        def interrupt(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
    if args.action == "plan":
        tasks = plan()
        print(f"{len(tasks)} tasks, {sum(map(len, tasks.values()))} fixed public seeds")
        return
    if args.action == "score":
        path = args.results
        if path is None:
            from huggingface_hub import hf_hub_download

            from .checkpoint import REPO

            path = hf_hub_download(REPO, REFERENCE, revision=args.revision)
        report = reference(path)
        show(report)
        if args.json:
            with args.json.open("x") as f:
                json.dump(report, f, indent=2)
        return
    if args.action in ("check", "run"):
        args.handson = args.handson.resolve(strict=True)
        # Resolving a venv's Python symlink would lose its site-packages.
        args.sim_python = args.sim_python.absolute()
        validate_checkout(args.handson, args.sim_python)
        if args.action == "check":
            import subprocess

            subprocess.run(
                [str(args.sim_python), "-m", "handson.evaluation", "--check"],
                check=True,
                cwd=args.handson,
                env=sim_env(args.handson, ""),
            )
            print("Simulator CPU factories and all 4,100 candidate seeds checked")
            return
    import fcntl

    args.output = args.output.resolve()
    if args.action == "run":
        args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "report":
            report_run(args.output)
            return
        if not 1 <= args.limit <= 100 or args.timeout <= 0:
            raise ValueError("Invalid limit or timeout")
        from .checkpoint import verify

        args.checkpoint = args.checkpoint.resolve(strict=True)
        args.qwen_dir = args.qwen_dir.resolve(strict=True)
        verify(args.checkpoint)
        tasks = [args.task] if args.task else TASKS
        work = selections(tasks, args.limit, args.mode)
        args.gpus = args.gpus[: len(tasks)]
        spec = dict(
            tasks=tasks,
            mode=args.mode,
            limit=args.limit,
            revision=REVISION,
            model=IDENTITY,
            seed_manifest_sha256=PLAN_DIGEST,
            qwen_files={
                p.name: digest(p)
                for p in sorted(args.qwen_dir.iterdir())
                if p.suffix in (".json", ".txt", ".jinja")
            },
        )
        path = args.output / "run.json"
        if path.exists():
            if read(path) != spec:
                raise ValueError("Existing run settings differ. Choose a new output directory.")
        elif any(p.name != ".lock" for p in args.output.iterdir()):
            raise ValueError("Use a new or matching run directory")
        else:
            save(path, spec)
        try:
            dispatch(args, work)
        finally:
            report = report_run(args.output)
        if not report["complete"]:
            raise SystemExit("Incomplete evaluation. Inspect summary.json and attempt logs.")


if __name__ == "__main__":
    main()
