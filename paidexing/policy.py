"""Three RGB observations + EEF52 + instruction to a chunk of EEF52 commands."""

import json
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from .adapter import EpisodeAdapter, rigid, task_rule
from .geometry import REP, encode, restore_chunk, transform58
from .normalization import StepwiseWristNormalizer

CAMERAS = ("front", "wrist_left", "wrist_right")


def read_config(checkpoint):
    root = Path(checkpoint)
    config = yaml.safe_load((root / "config.yaml").read_text())
    m = config["model"]
    expected = {
        "action_dim": 58,
        "state_dim": 58,
        "horizon": 32,
        "action_output_hidden_dim": 67,
        "mot_layers": 32,
        "action_expert": "original_joint_prefix_v1",
        "use_state": True,
        "head_prediction": False,
        "head_motion_conditioning": False,
    }
    if (
        any(m.get(k) != v for k, v in expected.items())
        or config["data"].get("representation") != REP
    ):
        raise ValueError("Expected the PaiDexing HandsOn 65k policy checkpoint")
    if not all(
        m["joint58_rvq"].get(k)
        for k in ("continuous_prefix_only", "vlm_state_token", "parallel_hands")
    ):
        raise ValueError("Expected a continuous prefix and an observation state token")
    return config


def prepare(packet):
    task = str(np.asarray(packet["task"]).item())
    sides = task_rule(task)["active_sides"]
    state = np.asarray(packet["state"], dtype=np.float32)
    if state.shape != (52,) or not np.isfinite(state).all():
        raise ValueError("Expected finite state with shape [52]")
    images = []
    for name in CAMERAS:
        a = np.asarray(packet[name])
        if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) == 0:
            raise ValueError(f"{name} must be an H x W x 3 uint8 RGB array")
        images.append(Image.fromarray(a).resize((256, 256), Image.Resampling.BICUBIC))
    prompt = np.asarray(packet["prompt"]).item()
    seed = np.asarray(packet["seed"]).item()
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4096:
        raise ValueError("Expected a nonempty instruction of up to 4096 characters")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Expected a nonnegative 64-bit request seed")
    return {"state": state, "images": images, "prompt": prompt, "seed": seed, "active": sides}


def tokenize(processor, samples):
    texts = []
    options = (
        {"enable_thinking": False} if "enable_thinking" in str(processor.chat_template) else {}
    )
    for sample in samples:
        content = [{"type": "image", "image": im} for im in sample["images"]]
        content.append(
            {
                "type": "text",
                "text": f"Instruction: {sample['prompt']}\nPredict the future hand actions.",
            }
        )
        texts.append(
            processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=False,
                **options,
            )
        )
    batch = processor(
        text=texts,
        images=[s["images"] for s in samples],
        padding=True,
        return_tensors="pt",
        add_special_tokens=False,
    )
    ids = batch["input_ids"]
    grid = batch["image_grid_thw"]
    pad = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    if (
        ids.shape[1] > 1024
        or grid.shape != (3 * len(samples), 3)
        or not torch.all(grid == grid.new_tensor([1, 16, 16]))
        or not torch.all((ids == pad).sum(-1) == 192)
    ):
        raise ValueError("Expected three 64-token views and a prefix of at most 1024 tokens")
    return batch


class Policy:
    def __init__(self, checkpoint, qwen_dir, device="cuda:0"):
        from transformers import AutoProcessor

        from .model import load_model

        root = Path(checkpoint)
        cfg = read_config(root)
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Use a BF16-capable CUDA GPU or CPU")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Select --device cpu for a CPU check.")
        self.nominal = rigid(cfg["data"]["public_nominal_world_T_head_optical"])
        self.inverse = np.linalg.inv(self.nominal)
        stats = json.loads((root / "normalization.json").read_text())
        self.state_norm = StepwiseWristNormalizer(stats, "state")
        self.action_norm = StepwiseWristNormalizer(stats, "action")
        qwen = Path(qwen_dir).resolve(strict=True)
        self.processor = AutoProcessor.from_pretrained(qwen, local_files_only=True)
        m = dict(cfg["model"], local_model_path=str(qwen))
        if self.device.type == "cpu":
            m.update(linear_attention_impl="torch", causal_conv_impl="torch")
        self.model = load_model(root, m, self.device)

    @torch.inference_mode()
    def predict_prepared(self, samples):
        if not 1 <= len(samples) <= 4:
            raise ValueError("Expected 1 to 4 observations")
        anchors = [transform58(encode(s["state"]), self.inverse) for s in samples]
        state = torch.from_numpy(np.stack([self.state_norm.encode(v) for v in anchors])).to(
            self.device
        )
        prefix = {k: v.to(self.device) for k, v in tokenize(self.processor, samples).items()}
        mask = torch.tensor(
            [
                [side in s["active"] for side in ("left", "right") for _ in range(29)]
                for s in samples
            ],
            device=self.device,
        )[:, None, :].expand(-1, 32, -1)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            y = self.model(prefix, state, [s["seed"] for s in samples], mask).float().cpu().numpy()
        result = np.stack(
            [
                restore_chunk(
                    self.action_norm, chunk, anchor, self.nominal, s["active"], s["state"]
                )
                for chunk, anchor, s in zip(y, anchors, samples)
            ]
        )
        if result.shape != (len(samples), 32, 52) or not np.isfinite(result).all():
            raise RuntimeError("Invalid predicted actions")
        return result

    def predict(self, packet):
        """Full 32-step prediction in nominal coordinates."""
        return self.predict_prepared([prepare(packet)])[0]

    def predict_world(self, packet, initial_state, world_T_head_optical):
        """Full prediction with the local evaluation's episode adapter."""
        task = str(np.asarray(packet["task"]).item())
        adapter = EpisodeAdapter(task, initial_state, self.nominal, world_T_head_optical)
        request = dict(packet, state=adapter.state(packet["state"]))
        return adapter.actions(self.predict(request))
