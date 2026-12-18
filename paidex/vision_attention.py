"""Batch equal-length images without allowing attention across images."""

from types import MethodType

from torch.nn import functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5VisionAttention,
    apply_rotary_pos_emb_vision,
)


def batched_vision_forward(
    self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs
):
    segments = cu_seqlens.numel() - 1
    total = hidden_states.shape[0]
    if max_seqlen is None:
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        equal = bool(lengths) and len(set(lengths)) == 1
        length = lengths[0] if equal else 0
    else:
        length = int(max_seqlen)
        equal = total == segments * length
    if self.config._attn_implementation != "sdpa" or not equal:
        return self._unbatched_forward(
            hidden_states, cu_seqlens, position_embeddings, max_seqlen, **kwargs
        )
    q, k, v = (
        self.qkv(hidden_states)
        .reshape(total, 3, self.num_heads, self.head_dim)
        .permute(1, 0, 2, 3)
        .unbind(0)
    )
    q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
    q, k, v = [
        x.reshape(segments, length, self.num_heads, self.head_dim).transpose(1, 2)
        for x in (q, k, v)
    ]
    y = F.scaled_dot_product_attention(
        q,
        k,
        v,
        dropout_p=self.attention_dropout if self.training else 0.0,
        is_causal=False,
        scale=self.scaling,
    )
    return self.proj(y.transpose(1, 2).reshape(total, self.dim))


def enable_batched_vision_attention(backbone):
    count = 0
    for module in backbone.modules():
        if isinstance(module, Qwen3_5VisionAttention) and not hasattr(module, "_unbatched_forward"):
            module._unbatched_forward = module.forward
            module.forward = MethodType(batched_vision_forward, module)
            count += 1
    return count
