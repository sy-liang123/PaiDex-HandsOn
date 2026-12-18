"""Fetch the three release files and tokenizer assets separately."""

import hashlib
from pathlib import Path

CHECKPOINT = "weights/checkpoint-0065000"
REPO = "lsy2021/PaiDexing-HandsOn-Eval"
DIGESTS = {
    "config.yaml": "43e16421f264a69494e9c17bce367a16d953d233d61c3d61e7147c3a107f1167",
    "model.pt": "b4363a08fa1c1f4d0492ccf42e701848cb99653b846d25ce9c18989f9dd09508",
    "normalization.json": "f4fa50676e67b7041c8e4b72abc1523108f26fc4b1119e7db69406c210046dd9",
}


def verify(root):
    for name, expected in DIGESTS.items():
        with (Path(root) / name).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Digest mismatch for {name}")
    print("Verified all three PaiDexing 65k files.")


def download(root, revision):
    from huggingface_hub import snapshot_download

    snapshot_download(
        REPO,
        revision=revision,
        allow_patterns=[f"{CHECKPOINT}/{n}" for n in DIGESTS],
        local_dir=root,
    )
    verify(Path(root) / CHECKPOINT)
    snapshot_download(
        "Qwen/Qwen3.5-4B",
        allow_patterns=["*.json", "*.jinja", "merges.txt", "LICENSE"],
        local_dir=Path(root) / "qwen",
    )
