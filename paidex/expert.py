"""Joint-prefix action expert for 32-step continuous predictions."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Projector(nn.Sequential):
    def __init__(self, source, target):
        super().__init__(
            nn.Linear(source, target, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(target, target, bias=False),
        )


def rope(x, positions):
    dim = x.shape[-1]
    inv = 10000 ** (-torch.arange(0, dim, 2, device=x.device).float() / dim)
    angle = positions[:, None, :, None].float() * inv
    angle = torch.cat([angle, angle], -1)
    left, right = x.chunk(2, -1)
    rotated = torch.cat([-right, left], -1)
    return x * angle.cos().to(x.dtype) + rotated * angle.sin().to(x.dtype)


def rotate_with_factors(x, cos, sin):
    left, right = x.chunk(2, -1)
    return x * cos + torch.cat([-right, left], -1) * sin


def attention_context(prefix_mask, action_mask, head_dim, dtype):
    b, s = action_mask.shape
    prefix_positions = prefix_mask.long().cumsum(-1) - 1
    positions = prefix_mask.sum(-1)[:, None] + torch.arange(s, device=prefix_mask.device)[None]
    inv = 10000 ** (-torch.arange(0, head_dim, 2, device=prefix_mask.device).float() / head_dim)
    factors = []
    for p in (positions, prefix_positions):
        angle = p[:, None, :, None].float() * inv
        angle = torch.cat([angle, angle], -1)
        factors.extend((angle.cos().to(dtype), angle.sin().to(dtype)))
    own = (
        torch.ones(s, s, device=prefix_mask.device, dtype=torch.bool).tril()[None].expand(b, -1, -1)
    )
    own = own & action_mask[:, None, :]
    mask = torch.cat([prefix_mask[:, None, :].expand(-1, s, -1), own], -1)[:, None]
    return (*factors, mask)


class JointAttention(nn.Module):
    def __init__(self, width, heads, memory_width):
        super().__init__()
        if width % heads or (width // heads) % 2:
            raise ValueError("MoT head dimension must be even")
        self.heads = heads
        self.qkv = nn.Linear(width, width * 3)
        self.memory_kv = nn.Linear(memory_width, width * 2, bias=False)
        self.q_norm = nn.RMSNorm(width // heads, eps=1e-6)
        self.k_norm = nn.RMSNorm(width // heads, eps=1e-6)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, memory, prefix_mask, action_mask, context=None):
        b, s, w = x.shape
        q, k, v = self.qkv(x).reshape(b, s, 3, self.heads, -1).unbind(2)
        mk, mv = self.memory_kv(memory).reshape(b, memory.shape[1], 2, self.heads, -1).unbind(2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        mk = self.k_norm(mk).transpose(1, 2)
        # Prefix padding is never visible; positions count valid prefix tokens.
        if context is None:
            context = attention_context(prefix_mask, action_mask, w // self.heads, q.dtype)
        cos, sin, prefix_cos, prefix_sin, mask = context
        q, k = rotate_with_factors(q, cos, sin), rotate_with_factors(k, cos, sin)
        mk = rotate_with_factors(mk, prefix_cos, prefix_sin)
        k = torch.cat([mk, k], -2)
        v = torch.cat([mv.transpose(1, 2), v.transpose(1, 2)], -2)
        # XR1 causal action attention, plus bidirectional visibility to observed prefix.
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        return self.out(y.transpose(1, 2).reshape(b, s, w))


class MoTLayer(nn.Module):
    def __init__(self, width, heads, memory_width):
        super().__init__()
        self.attn = JointAttention(width, heads, memory_width)
        self.norm1 = nn.RMSNorm(width, eps=1e-6)
        self.norm2 = nn.RMSNorm(width, eps=1e-6)
        self.gate = nn.Linear(width, width * 4, bias=False)
        self.up = nn.Linear(width, width * 4, bias=False)
        self.down = nn.Linear(width * 4, width, bias=False)
        self.adaln_table = nn.Parameter(torch.randn(6, width) / math.sqrt(width))

    def forward(self, x, memory, prefix_mask, action_mask, timestep, context=None):
        shift1, scale1, gate1, shift2, scale2, gate2 = (self.adaln_table[None] + timestep).chunk(
            6, 1
        )
        x = x + gate1 * self.attn(
            self.norm1(x) * (1 + scale1) + shift1, memory, prefix_mask, action_mask, context
        )
        z = self.norm2(x) * (1 + scale2) + shift2
        return x + gate2 * self.down(F.silu(self.gate(z)) * self.up(z))


class MoTActionHead(nn.Module):
    def __init__(
        self,
        action_dim,
        memory_width,
        width=1024,
        layers=36,
        heads=8,
        state_dim=None,
        use_state=True,
        final_norm="none",
        head_motion_conditioning=False,
        horizon=32,
    ):
        super().__init__()
        self.action_in = Projector(action_dim, width)
        self.use_state = bool(use_state)
        self.state_in = Projector(state_dim or action_dim, width) if self.use_state else None
        self.head_motion_conditioning = bool(head_motion_conditioning)
        self.horizon = horizon
        if self.head_motion_conditioning:
            # Ordered 32 x (motion9 + seconds1), compressed to ONE token.
            self.head_motion_in = Projector(horizon * 10, width)
        if final_norm not in ("none", "rmsnorm"):
            raise ValueError(f"Unknown MoT final norm: {final_norm}")
        # Normalize hidden features, never the predicted action/velocity.
        # Identity preserves legacy checkpoint keys and forward behavior.
        self.final_norm = nn.RMSNorm(width, eps=1e-6) if final_norm == "rmsnorm" else nn.Identity()
        self.action_out = Projector(width, action_dim)
        self.sink = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.time = nn.Sequential(
            nn.Linear(256, width, bias=False), nn.SiLU(), nn.Linear(width, width * 6)
        )
        self.layers = nn.ModuleList([MoTLayer(width, heads, memory_width) for _ in range(layers)])
        self.width = width
        self.precompute_context = True

    def head_token(self, head_motion, head_time, action):
        b, h = action.shape[:2]
        if (
            head_motion is None
            or head_time is None
            or head_motion.shape != (b, self.horizon, 9)
            or h != self.horizon
            or head_time.shape != (b, h)
        ):
            raise ValueError("Expected complete head_motion[B,H,9] and time[B,H]")
        if (
            not torch.isfinite(head_motion).all()
            or not torch.isfinite(head_time).all()
            or (head_time <= 0).any()
            or (torch.diff(head_time, dim=1) <= 0).any()
        ):
            raise ValueError(
                "Complete finite head motion and increasing positive time offsets required"
            )
        # Fixed slots preserve ordering. Invalid samples are removed from the dataset.
        values = torch.cat([head_motion, head_time[..., None]], dim=-1)
        return self.head_motion_in(values.to(action.dtype).reshape(b, 1, -1))

    def forward(
        self, action, state, t, memories, prefix_mask, mask, head_motion=None, head_time=None
    ):
        frequencies = torch.exp(-math.log(10000) * torch.arange(128, device=t.device).float() / 128)
        angle = t[:, None].float() * 1000 * frequencies
        time = self.time(torch.cat([angle.cos(), angle.sin()], -1).to(action.dtype)).view(
            -1, 6, self.width
        )
        tokens = [self.sink.expand(action.shape[0], -1, -1)]
        if self.use_state:
            tokens.append(self.state_in(state[:, None]))
        prefix_tokens = len(tokens)
        prefix_valid = torch.ones(
            action.shape[0], prefix_tokens, dtype=torch.bool, device=action.device
        )
        if self.head_motion_conditioning:
            head = self.head_token(head_motion, head_time, action)
            tokens.append(head)
            prefix_tokens += 1
            prefix_valid = torch.ones(
                action.shape[0], prefix_tokens, dtype=torch.bool, device=action.device
            )
        elif any(value is not None for value in (head_motion, head_time)):
            raise ValueError("Head data supplied to a model without head conditioning")
        tokens.append(self.action_in(action * mask))
        x = torch.cat(tokens, 1)
        token_mask = torch.cat(
            [
                prefix_valid,
                mask.any(-1),
            ],
            -1,
        )
        context = (
            attention_context(
                prefix_mask, token_mask, self.width // self.layers[0].attn.heads, x.dtype
            )
            if self.precompute_context
            else None
        )
        for i, layer in enumerate(self.layers):
            x = layer(
                x,
                memories[min(i * len(memories) // len(self.layers), len(memories) - 1)],
                prefix_mask,
                token_mask,
                time,
                context,
            )
        return self.action_out(self.final_norm(x[:, prefix_tokens:]))
