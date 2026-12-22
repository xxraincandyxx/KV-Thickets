"""V1 single-field hook for Qwen3 and Gemma 4, including mixed layer shapes."""

import importlib
import os
from functools import partial

import torch

from .fields import layer_index_from_name

GEMMA4_TYPES = frozenset({"gemma4", "gemma4_unified"})
GEMMA4_TEXT_TYPES = frozenset({"gemma4_text", "gemma4_unified_text"})


def config_geometry(config: dict) -> dict:
    text = config.get("text_config", config)
    if text.get("num_kv_shared_layers", 0):
        raise ValueError("cross-layer shared KV needs a separate intervention contract")
    layers = int(text["num_hidden_layers"])
    heads = int(text.get("num_key_value_heads", text["num_attention_heads"]))
    dim = int(text.get("head_dim") or text["hidden_size"] // text["num_attention_heads"])
    result = {"num_layers": layers, "num_kv_heads": heads, "head_dim": dim}
    if text.get("model_type") in GEMMA4_TEXT_TYPES:
        overrides = text.get("per_layer_config", {})
        shapes = []
        for index, kind in enumerate(text["layer_types"]):
            spec = overrides.get(str(index), overrides.get(index, {}))
            if kind == "full_attention" and "global_head_dim" in text:
                spec = {"num_key_value_heads": text["num_global_key_value_heads"], "head_dim": text["global_head_dim"]}
            shapes.append([int(spec.get("num_key_value_heads", heads)), int(spec.get("head_dim", dim))])
        if len(shapes) != layers:
            raise ValueError("layer types do not cover the decoder")
        result.update(layer_shapes=shapes, num_kv_heads=max(h for h, _ in shapes), head_dim=max(d for _, d in shapes))
    return result


_FIELDS = None
GEMMA4_ARCHITECTURES = {
    "Gemma4ForConditionalGeneration", "Gemma4ForCausalLM", "Gemma4UnifiedForConditionalGeneration",
}


def restore_gemma_config(config, *, raw):
    if getattr(config, "model_type", None) in GEMMA4_TYPES:
        text = config.text_config
        text.allow_global_per_layer_attribute_access = True
        for key in ("global_head_dim", "num_global_key_value_heads"):
            if key in raw:
                setattr(text, key, raw[key])
    return config


class V1PrefixFields:
    def __init__(self, geometry: dict, prefix_length: int, device="cuda:0"):
        if prefix_length <= 0:
            raise ValueError("prefix_length must be positive")
        self.geometry = geometry
        self.prefix_length = prefix_length
        self.device = device
        self.shapes = geometry.get("layer_shapes", [[geometry["num_kv_heads"], geometry["head_dim"]]] * geometry["num_layers"])
        self.deltas = None
        self.positions = None
        self.updates = [0] * geometry["num_layers"]
        self.closed = False

    def set_candidate(self, candidate):
        if candidate is not None:
            raise ValueError("V1 prefix fields require stored raw deltas")
        self.deltas = None

    def close(self):
        self.deltas = None
        self.positions = None
        self.closed = True

    def set_raw_delta(self, delta):
        g = self.geometry
        expected = (g["num_layers"], 2, self.prefix_length, g["num_kv_heads"], g["head_dim"])
        if tuple(delta.shape) != expected:
            raise ValueError(f"field shape differs from {expected}")
        native = []
        for layer, (heads, dim) in enumerate(self.shapes):
            if torch.count_nonzero(delta[layer, :, :, heads:]) or torch.count_nonzero(delta[layer, :, :, :heads, dim:]):
                raise ValueError("unused field dimensions must be zero")
            native.append(delta[layer, :, :, :heads, :dim].to(device=self.device, dtype=torch.bfloat16).contiguous())
        self.deltas = native

    def apply(self, layer, key, value):
        self.updates[layer] += 1
        if self.deltas is None:
            return key, value
        positions = self.positions
        heads, dim = self.shapes[layer]
        if (positions is None or positions.ndim != 1 or positions.shape[0] != key.shape[0]
                or key.shape != value.shape or key.shape[-1] != heads * dim):
            raise RuntimeError(f"V1 KV mismatch: layer={layer} positions={None if positions is None else tuple(positions.shape)} "
                               f"key={tuple(key.shape)} value={tuple(value.shape)} native={(heads, dim)}")
        keep = ((positions >= 0) & (positions < self.prefix_length))[:, None, None]
        index = positions.clamp(0, self.prefix_length - 1)
        output = []
        for stream, states in enumerate((key, value)):
            noise = self.deltas[layer][stream].index_select(0, index) * keep
            output.append((states.view(-1, heads, dim) + noise).view_as(states))
        return tuple(output)


def install(fields: V1PrefixFields, architecture: str) -> None:
    global _FIELDS

    if architecture == "Qwen3ForCausalLM":
        module, name = "qwen3", "Qwen3ForCausalLM"
    elif architecture in GEMMA4_ARCHITECTURES:
        module, name = "gemma4", "Gemma4Model"
    else:
        raise ValueError(f"unsupported V1 prefix architecture: {architecture}")
    model = getattr(importlib.import_module(f"vllm.model_executor.models.{module}"), name)
    attention = importlib.import_module("vllm.model_executor.layers.attention").Attention
    if _FIELDS is not None and not _FIELDS.closed:
        raise RuntimeError("build one V1 prefix engine at a time")
    _FIELDS = fields
    original_model = model.forward
    original_init, original_forward = attention.__init__, attention.forward

    def model_forward(self, *args, **kwargs):
        positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
        if positions is None or positions.ndim != 1:
            raise RuntimeError("V1 prefix fields require flat token positions")
        _FIELDS.positions = positions
        return original_model(self, *args, **kwargs)

    if not getattr(model.forward, "_randkv_v1_positions", False):
        model_forward._randkv_v1_positions = True
        model.forward = model_forward
    if getattr(attention.forward, "_randkv_v1", False):
        return

    def attention_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        try:
            index = layer_index_from_name(self.layer_name)
        except ValueError:
            index = None
        if index is not None:
            if index >= len(_FIELDS.shapes) or tuple(_FIELDS.shapes[index]) != (self.num_kv_heads, self.head_size):
                raise RuntimeError(f"V1 layer geometry differs: {self.layer_name}")
        self._randkv_v1_layer = index

    def attention_forward(self, query, key, value, *args, **kwargs):
        index = self._randkv_v1_layer
        if index is not None and key is not None and value is not None:
            key, value = _FIELDS.apply(index, key, value)
        return original_forward(self, query, key, value, *args, **kwargs)

    attention_forward._randkv_v1 = True
    attention.__init__, attention.forward = attention_init, attention_forward


def load_engine(model_path, prefix_length, *, max_model_len=2048):
    """Build a single-device V1 engine from a local checkpoint directory."""
    import json
    from pathlib import Path

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    config = json.loads((Path(model_path) / "config.json").read_text())
    fields = V1PrefixFields(config_geometry(config), prefix_length)
    install(fields, config["architectures"][0])
    from vllm import LLM

    options = {}
    if config["model_type"] in GEMMA4_TYPES:
        options["limit_mm_per_prompt"] = {"image": 0, "audio": 0, "video": 0}
        options["hf_overrides"] = partial(restore_gemma_config, raw=config["text_config"])
    engine = LLM(
        model=str(model_path), dtype="bfloat16", enforce_eager=True,
        enable_prefix_caching=False, max_model_len=max_model_len,
        async_scheduling=False, generation_config="vllm", **options,
    )
    return engine, fields
