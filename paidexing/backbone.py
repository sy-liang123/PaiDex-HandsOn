import inspect
from pathlib import Path

import torch
from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5

_REFERENCE_CHUNK = inspect.unwrap(modeling_qwen3_5.torch_chunk_gated_delta_rule)
_REFERENCE_RECURRENT = inspect.unwrap(modeling_qwen3_5.torch_recurrent_gated_delta_rule)
_REFERENCE_CONV = inspect.unwrap(modeling_qwen3_5.causal_conv1d_fn)


def build_backbone(config):
    if config.get("causal_conv_impl") == "fla":
        from fla.modules.conv import causal_conv1d

        def conv(hidden_states, weight, bias=None, activation=None, **kwargs):
            if not hidden_states.is_cuda or activation not in (None, "silu", "swish"):
                return _REFERENCE_CONV(hidden_states, weight, bias, activation, **kwargs)
            dtype = (
                torch.get_autocast_dtype("cuda")
                if torch.is_autocast_enabled("cuda")
                else weight.dtype
            )
            x = hidden_states.to(dtype).transpose(1, 2)
            w = weight.to(dtype)
            if w.data_ptr() % 16:
                w = w.clone()
            b = None if bias is None else bias.to(dtype)
            if b is not None and b.data_ptr() % 16:
                b = b.clone()
            y, _ = causal_conv1d(x, w, bias=b, activation=activation, backend="triton")
            return y.transpose(1, 2).to(hidden_states.dtype)

        modeling_qwen3_5.causal_conv1d_fn = conv
    else:
        modeling_qwen3_5.causal_conv1d_fn = _REFERENCE_CONV
    if config.get("linear_attention_impl") == "fla":
        from fla.ops.gated_delta_rule import (
            chunk_gated_delta_rule,
            fused_recurrent_gated_delta_rule,
        )

        def chunk(q, *args, **kwargs):
            return (chunk_gated_delta_rule if q.is_cuda else _REFERENCE_CHUNK)(q, *args, **kwargs)

        def recurrent(q, *args, **kwargs):
            return (fused_recurrent_gated_delta_rule if q.is_cuda else _REFERENCE_RECURRENT)(
                q, *args, **kwargs
            )

        modeling_qwen3_5.torch_chunk_gated_delta_rule = chunk
        modeling_qwen3_5.torch_recurrent_gated_delta_rule = recurrent
    else:
        # Transformers may auto-select Triton when FLA is installed on a CPU host.
        modeling_qwen3_5.torch_chunk_gated_delta_rule = _REFERENCE_CHUNK
        modeling_qwen3_5.torch_recurrent_gated_delta_rule = _REFERENCE_RECURRENT
    path = Path(config["local_model_path"])
    if not path.is_dir():
        raise FileNotFoundError(f"Local Qwen3.5 directory missing: {path}")
    native = AutoConfig.from_pretrained(path, local_files_only=True)
    if native.model_type != "qwen3_5":
        raise ValueError("Expected native Qwen3.5 multimodal checkpoint")
    dtype = getattr(torch, config.get("dtype", "bfloat16"))
    model = Qwen3_5ForConditionalGeneration._from_config(
        native, dtype=dtype, attn_implementation="sdpa"
    )
    from .vision_attention import enable_batched_vision_attention

    enable_batched_vision_attention(model)
    return model
