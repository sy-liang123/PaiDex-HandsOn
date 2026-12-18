"""Fixed synthetic input for a shape and determinism check."""

import numpy as np

rng = np.random.default_rng(44)
state = rng.uniform(-0.25, 0.25, 52).astype(np.float32)
images = {
    k: rng.integers(0, 256, (256, 456 if k == "front" else 452, 3), dtype=np.uint8)
    for k in ("front", "wrist_left", "wrist_right")
}
with open("sample.npz", "xb") as f:
    np.savez(
        f,
        state=state,
        initial_state=state,
        task="t03_cover_box",
        prompt="Cover the box.",
        seed=123,
        **images,
    )
