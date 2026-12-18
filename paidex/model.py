"""Checkpoint-compatible continuous policy. Only the action expert runs at inference."""

from pathlib import Path

import torch
from accelerate import init_empty_weights
from torch import nn

from .backbone import build_backbone
from .expert import MoTActionHead


class ContinuousPolicy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.backbone = build_backbone(cfg)
        text = self.backbone.config.text_config
        width = text.hidden_size
        self.memories = [
            i + 1 for i, kind in enumerate(text.layer_types) if kind == "full_attention"
        ]
        if not self.memories:
            raise ValueError("Missing full-attention prefix memories")
        self.action_head = MoTActionHead(
            58,
            width,
            cfg["mot_width"],
            cfg["mot_layers"],
            cfg["mot_heads"],
            58,
            final_norm=cfg["mot_final_norm"],
        )
        # The 65k hand-only projection retains the 67-wide hidden layer.
        self.action_head.action_out = nn.Sequential(
            nn.Linear(cfg["mot_width"], 67, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(67, 58, bias=False),
        )
        # Unused checkpoint parameters are kept so strict loading checks every key.
        self.discrete_queries = nn.Parameter(torch.empty(32, width))
        self.discrete_attention = nn.MultiheadAttention(
            width, text.num_attention_heads, batch_first=True
        )
        self.discrete_state = nn.Sequential(
            nn.Linear(58, width), nn.GELU(), nn.Linear(width, width)
        )
        self.discrete_out = nn.Linear(width, 58 * cfg["bins"])
        rvq = cfg["joint58_rvq"]
        self.marker = rvq["base_vocab_size"] + 16 * rvq["codebook_size"] + 1
        self.backbone.resize_token_embeddings(self.marker + 1, mean_resizing=False)
        self.vlm_state_projector = nn.Sequential(
            nn.Linear(58, width), nn.SiLU(), nn.Linear(width, width)
        )

    def encode(self, prefix, state):
        ids = prefix["input_ids"]
        marker = ids.new_full((len(ids), 1), self.marker)
        ids = torch.cat([ids, marker], dim=1)
        mask = torch.cat([prefix["attention_mask"], torch.ones_like(marker)], dim=1)
        inputs = dict(prefix, input_ids=ids, attention_mask=mask)
        if "mm_token_type_ids" in inputs:
            inputs["mm_token_type_ids"] = torch.cat(
                [inputs["mm_token_type_ids"], torch.zeros_like(marker)], dim=1
            )
        embed = self.backbone.get_input_embeddings()(ids)
        projected = self.vlm_state_projector(state.to(self.vlm_state_projector[0].weight.dtype))
        inputs["inputs_embeds"] = torch.where(
            ids.eq(self.marker)[..., None], projected[:, None].to(embed.dtype), embed
        )
        outputs = self.backbone.model(
            **inputs, output_hidden_states=True, use_cache=False, return_dict=True
        )
        return [outputs.hidden_states[i] for i in self.memories], mask.bool()

    def forward(self, prefix, state, seeds, mask):
        memories, valid = self.encode(prefix, state)
        # Each packet gets a fresh generator, even when batched with other tasks.
        x = torch.cat(
            [
                torch.randn(
                    1,
                    32,
                    58,
                    device=state.device,
                    dtype=state.dtype,
                    generator=torch.Generator(device=state.device).manual_seed(int(s)),
                )
                for s in seeds
            ]
        )
        x *= mask
        for i in range(10):
            t = torch.full((len(seeds),), i / 10, device=x.device, dtype=x.dtype)
            x = (x + self.action_head(x, state, t, memories, valid, mask) / 10) * mask
        return x


def load_model(checkpoint: Path, cfg, device):
    with init_empty_weights():
        model = ContinuousPolicy(cfg)
    weights = torch.load(checkpoint / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(weights, strict=True, assign=True)
    model.backbone.tie_weights()
    if any(t.is_meta for t in model.parameters()):
        raise ValueError("Uninitialized model parameters")
    return model.to(device=device, dtype=torch.bfloat16).eval()
