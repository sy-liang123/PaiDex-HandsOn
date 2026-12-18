import argparse
from pathlib import Path

import numpy as np

from .checkpoint import CHECKPOINT, download, verify


def main():
    parser = argparse.ArgumentParser(description="PaiDexing 65k HandsOn inference")
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("download")
    fetch.add_argument("--root", type=Path, default=Path("assets"))
    fetch.add_argument("--revision", default="main")
    for command in ("verify", "predict", "serve"):
        cmd = sub.add_parser(command)
        cmd.add_argument("--checkpoint", type=Path, default=Path("assets") / CHECKPOINT)
        if command == "verify":
            continue
        cmd.add_argument("--qwen-dir", type=Path, default=Path("assets/qwen"))
        cmd.add_argument("--device", default="cuda:0")
        if command == "serve":
            cmd.add_argument("--port", type=int, default=8000)
        else:
            cmd.add_argument("packet", type=Path)
            cmd.add_argument("--output", type=Path, default=Path("actions.npy"))
            cmd.add_argument(
                "--camera",
                type=Path,
                help="Episode camera_initial_000.json. Requires initial_state in the NPZ.",
            )
            cmd.add_argument("--full", action="store_true", help="Save all 32 predicted steps")
    a = parser.parse_args()
    if a.command == "download":
        return download(a.root, a.revision)
    if a.command == "verify":
        return verify(a.checkpoint)
    from .policy import Policy

    policy = Policy(a.checkpoint, a.qwen_dir, a.device)
    if a.command == "serve":
        from .server import make_server

        with make_server(policy, a.port, a.checkpoint.name) as srv:
            print(f"Listening on http://127.0.0.1:{srv.server_port}", flush=True)
            srv.serve_forever()
        return
    with np.load(a.packet, allow_pickle=False) as packet:
        if a.camera:
            from .adapter import read_camera

            pred = policy.predict_world(packet, packet["initial_state"], read_camera(a.camera))
        else:
            pred = policy.predict(packet)
    output = pred if a.full else pred[:16]
    with a.output.open("xb") as f:
        np.save(f, output, allow_pickle=False)
    print(f"Saved {output.shape} to {a.output}")


if __name__ == "__main__":
    main()
