"""Send a trusted, nominal-frame NPZ packet to a local policy server."""

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("packet", type=Path)
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--output", type=Path, default=Path("http_actions.npy"))
args = parser.parse_args()
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
url = f"http://127.0.0.1:{args.port}"
with opener.open(url, timeout=10) as response:
    metadata = json.load(response)
if metadata.get("model") != "PaiDexing" or metadata.get("step") != 65000:
    raise ValueError("Unexpected server")
with opener.open(url, args.packet.read_bytes(), timeout=180) as response:
    result = json.load(response)
actions = np.asarray(result["actions"], dtype=np.float32)
if actions.shape != (16, 52) or not np.isfinite(actions).all():
    raise ValueError("Invalid response")
with args.output.open("xb") as f:
    np.save(f, actions, allow_pickle=False)
print(f"Saved {actions.shape} to {args.output}")
