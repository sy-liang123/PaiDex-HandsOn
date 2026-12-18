"""Single-model microbatch service for trusted, local EEF52 clients."""

import io
import json
import logging
import queue
import threading
import time
import zipfile
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from .policy import prepare

MAX_PACKET = 16 * 1024**2


def unpack(body, episode=None):
    if not 0 < len(body) <= MAX_PACKET:
        raise ValueError("Invalid packet size")
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        if len(z.infolist()) > 16 or sum(x.file_size for x in z.infolist()) > MAX_PACKET:
            raise ValueError("Packet too large")
    with np.load(io.BytesIO(body), allow_pickle=False) as packet:
        sample = prepare(packet)
        if episode is not None:
            sample["task"] = str(packet["task"].item())
            sample["request"] = int(packet["request"].item())
        return sample


class Batcher:
    def __init__(self, policy):
        self.policy = policy
        self.requests = queue.Queue(maxsize=32)
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def run(self):
        batch_id = 0
        while True:
            batch = [self.requests.get()]
            deadline = time.monotonic() + 0.004
            while len(batch) < 4:
                wait = deadline - time.monotonic()
                if wait <= 0:
                    break
                try:
                    batch.append(self.requests.get(timeout=wait))
                except queue.Empty:
                    break
            try:
                actions = self.policy.predict_prepared([s for s, _ in batch])
                batch_id += 1
                for i, (sample, future) in enumerate(batch):
                    future.set_result(
                        {
                            "actions": actions[i, :16].tolist(),
                            "batch_size": len(batch),
                            "batch_id": batch_id,
                            "row": i,
                            "request_seed": sample["seed"],
                        }
                    )
            except Exception as exc:
                logging.exception("Inference failed")
                for _, future in batch:
                    if not future.done():
                        future.set_exception(exc)

    def submit(self, sample):
        future = Future()
        self.requests.put_nowait((sample, future))
        return future.result(timeout=165)


def make_server(policy, port, identity):
    return make_endpoint(Batcher(policy), port, identity)


def make_endpoint(batcher, port, identity, episode=None):

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(180)

        def reply(self, status, payload):
            body = json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(
                200,
                {
                    "model": "PaiDexing",
                    "checkpoint": identity,
                    "step": 65000,
                    "action_dim": 52,
                    "model_horizon": 32,
                    "execute_steps": 16,
                    "flow_steps": 10,
                    "coordinates": "world" if episode is not None else "nominal",
                    "camera": "front_wrist_left_wrist_right_256",
                },
            )

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= MAX_PACKET:
                    return self.reply(413, {"error": "Invalid packet size"})
                sample = unpack(self.rfile.read(size), episode)
            except (KeyError, ValueError, TypeError, EOFError, zipfile.BadZipFile) as exc:
                return self.reply(400, {"error": str(exc)})
            try:
                answer = (
                    batcher.submit(sample) if episode is None else episode.predict(batcher, sample)
                )
            except (queue.Full, TimeoutError):
                return self.reply(503, {"error": "Policy busy"})
            except Exception:
                logging.exception("Policy request failed")
                return self.reply(500, {"error": "Inference failed"})
            self.reply(200, answer)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
