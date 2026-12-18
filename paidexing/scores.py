"""Local 41-task evaluation plan and independent score calculation."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
TASKS = sorted(json.loads((ROOT / "tasks.json").read_text()))
REFERENCE = "HandsOn_eval_v1/PaiDexing_65k/results.jsonl"
REFERENCE_DIGEST = "8e646c253c484c1de3c51c2b886eadda04ea35fca9c91fbb82d3f7dc3577a26c"
PLAN_DIGEST = "2029ade31d68424220ff639f94f6faaddd123932711f34861d7fb7e4769feeb6"


def public_seed(task, candidate):
    token = json.dumps(["handson-eval-v1", "public", task, candidate], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big") & 0x7FFFFFFF


def plan():
    file = ROOT / "seeds.csv"
    if hashlib.sha256(file.read_bytes()).hexdigest() != PLAN_DIGEST:
        raise ValueError("Changed reference plan")
    tasks = {t: [] for t in TASKS}
    with file.open() as f:
        for r in csv.DictReader(f):
            t = r["task"]
            c, s = int(r["candidate"]), int(r["seed"])
            if not 0 <= c < 200 or s != public_seed(t, c):
                raise ValueError(f"Invalid candidate {t} C{c}")
            tasks[t].append(c)
    if len(tasks) != 41 or any(len(v) != 100 or sorted(set(v)) != v for v in tasks.values()):
        raise ValueError("Expected 41 tasks with 100 distinct candidates each")
    return tasks


def summarize(rows, expected):
    seen = set()
    counts = Counter()
    wins = Counter()
    for r in rows:
        t, c = r["task"], r["candidate"]
        if (
            type(c) is not int
            or t not in expected
            or c not in expected[t]
            or r["seed"] != public_seed(t, c)
            or (t, c) in seen
            or type(r["success"]) is not bool
        ):
            raise ValueError(f"Unexpected or duplicate result for {t} C{c}")
        seen.add((t, c))
        counts[t] += 1
        wins[t] += int(r["success"])
    n = len(seen)
    successes = sum(wins.values())
    complete = all(counts[t] == len(cs) for t, cs in expected.items())
    result = dict(
        scored=n,
        successes=successes,
        planned=sum(map(len, expected.values())),
        complete=complete,
        official_submission=False,
        tasks={
            t: dict(
                scored=counts[t],
                successes=wins[t],
                percent=round(100 * wins[t] / counts[t], 4) if counts[t] else None,
            )
            for t in expected
        },
    )
    if complete and set(expected) == set(TASKS) and all(len(v) == 100 for v in expected.values()):
        # Each measured task has exactly 100 episodes. 9 other Core and 16 Transfer tasks get zero.
        result.update(
            measured_percent=round(successes / 41, 2),
            core50_percent=round(successes / 50, 2),
            transfer16_percent=0.0,
            overall66_percent=round(successes / 66, 2),
        )
    return result


def reference(path):
    payload = Path(path).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    rows = []
    rejected = 0
    for line in payload.splitlines():
        r = json.loads(line)
        if r["status"] == "reset_rejected":
            rejected += 1
        elif (
            r["status"] == "scored" and r["model"] == "PaiDexing" and r["checkpoint_step"] == 65000
        ):
            rows.append(r)
        else:
            raise ValueError("Unexpected row in reference results")
    report = summarize(rows, plan())
    if not report["complete"]:
        raise ValueError("Incomplete reference archive")
    report.update(
        reset_rejections=rejected,
        results_sha256=digest,
        matches_release_digest=digest == REFERENCE_DIGEST,
    )
    return report


def show(report):
    print(f"{report['scored']}/{report['planned']} scored, {report['successes']} successful")
    if "overall66_percent" in report:
        for name in (
            "measured_percent",
            "core50_percent",
            "transfer16_percent",
            "overall66_percent",
        ):
            print(f"{name} = {report[name]:.2f}%")
    if "matches_release_digest" in report:
        print("Matches local release SHA-256:", report["matches_release_digest"])
