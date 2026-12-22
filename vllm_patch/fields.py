"""Position-indexed fields for the V0 attention hook."""

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class NoiseCandidate:
    seed: int
    alpha_k: float
    alpha_v: float
    layers: tuple[int, ...] | None = None


def _mixed_seed(seed: int, layer: int, tag: str) -> int:
    payload = f"randkv-v1:{seed}:{layer}:{tag}".encode("ascii")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") & ((1 << 63) - 1)


_LAYER_NAME = re.compile(r"layers\.(\d+)\.")


def layer_index_from_name(layer_name: str) -> int:
    """Recover the decoder layer index from a vLLM attention layer prefix.

    vLLM names attention layers ``model.layers.<i>.self_attn.attn``; the index
    is the only per-layer key available inside ``Attention.forward``.
    """
    match = _LAYER_NAME.search(layer_name)
    if match is None:
        raise ValueError(f"cannot recover a layer index from {layer_name!r}")
    return int(match.group(1))


class PrefixNoiseFields:
    """Persistent field slots. Calibrate on the clean prefix or load raw deltas."""

    def __init__(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        prefix_length: int,
        dtype: torch.dtype,
        device: torch.device | str = "cpu",
        candidate_capacity: int = 1,
    ) -> None:
        if num_layers <= 0 or num_kv_heads <= 0 or head_dim <= 0:
            raise ValueError("attention geometry must be positive")
        if prefix_length <= 0:
            raise ValueError("prefix_length must be positive")
        if candidate_capacity <= 0:
            raise ValueError("candidate_capacity must be positive")
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.prefix_length = prefix_length
        self.dtype = dtype
        self.device = torch.device(device)
        self.candidate_capacity = candidate_capacity
        shape = (num_layers, candidate_capacity, 2, prefix_length, num_kv_heads, head_dim)
        # One persistent device allocation with axes
        # [layer, candidate-slot, K/V, position, kv-head, dimension].  The
        # legacy lists remain strict slot-zero views for existing callers.
        self.candidate_fields = torch.zeros(shape, dtype=dtype, device=self.device)
        self.k_fields = [self.candidate_fields[layer, 0, 0] for layer in range(num_layers)]
        self.v_fields = [self.candidate_fields[layer, 0, 1] for layer in range(num_layers)]
        self.rms_k = [1.0] * num_layers
        self.rms_v = [1.0] * num_layers
        self.candidate: NoiseCandidate | None = None
        self.candidates: tuple[NoiseCandidate | None, ...] = (None,)
        self.active_candidate_count = 1
        self.raw_delta = False

    @property
    def field_source(self) -> str | None:
        """What the buffers currently hold: a candidate seed, a raw delta, or nothing."""
        if self.raw_delta:
            return "raw"
        if self.candidate is not None:
            return "candidate"
        return None

    def set_raw_delta(self, delta: torch.Tensor) -> None:
        """Load an absolute delta with axes [layer, K/V, position, head, channel]."""
        expected = (self.num_layers, 2, self.prefix_length, self.num_kv_heads, self.head_dim)
        if tuple(delta.shape) != expected:
            raise ValueError(f"raw delta shape {tuple(delta.shape)} does not match the engine geometry {expected}")
        self.set_raw_deltas(delta.unsqueeze(0))

    def set_raw_deltas(self, deltas: torch.Tensor) -> None:
        """Load candidate-major absolute deltas into stable field slots.

        The public bank shape is ``[candidate, layer, K/V, position,
        kv-head, dimension]``. Values are copied verbatim after the configured
        device/dtype conversion; support and per-block energy are therefore
        properties of the supplied fields, never rescaled here.
        """
        expected_tail = (self.num_layers, 2, self.prefix_length, self.num_kv_heads, self.head_dim)
        if deltas.ndim != 6 or tuple(deltas.shape[1:]) != expected_tail:
            raise ValueError(
                f"raw delta bank shape {tuple(deltas.shape)} does not match "
                f"(candidate, {', '.join(str(value) for value in expected_tail)})"
            )
        count = int(deltas.shape[0])
        if count <= 0:
            raise ValueError("raw delta bank must contain at least one candidate")
        if count > self.candidate_capacity:
            raise ValueError(f"{count} raw deltas exceed field capacity {self.candidate_capacity}")
        self.candidate_fields.zero_()
        for slot in range(count):
            self.candidate_fields[:, slot].copy_(deltas[slot].to(device=self.device, dtype=self.dtype))
        self.candidate = None
        self.candidates = ()
        self.active_candidate_count = count
        self.raw_delta = True

    def set_rms(self, rms_k: Sequence[float], rms_v: Sequence[float]) -> None:
        if len(rms_k) != self.num_layers or len(rms_v) != self.num_layers:
            raise ValueError("K/V RMS arrays must cover every layer")
        self.rms_k = [float(value) for value in rms_k]
        self.rms_v = [float(value) for value in rms_v]
        if not self.raw_delta and any(candidate is not None for candidate in self.candidates):
            self.set_candidates(self.candidates)

    def set_candidate(self, candidate: NoiseCandidate | None) -> None:
        """Refill both buffers for ``candidate``; ``None`` is the zero-noise arm."""
        self.set_candidates((candidate,))

    def set_candidates(self, candidates: Sequence[NoiseCandidate | None]) -> None:
        """Fill stable candidate slots for one interleaved vLLM batch."""
        if not candidates:
            raise ValueError("at least one candidate is required")
        if len(candidates) > self.candidate_capacity:
            raise ValueError(
                f"{len(candidates)} candidates exceed field capacity {self.candidate_capacity}"
            )
        self.candidates = tuple(candidates)
        self.active_candidate_count = len(candidates)
        # Preserve the public single-candidate marker and slot-zero views.
        self.candidate = candidates[0]
        self.raw_delta = False
        self.candidate_fields.zero_()
        for slot, candidate in enumerate(candidates):
            if candidate is None:
                continue
            self._fill_slot(slot, candidate)

    def _fill_slot(self, slot: int, candidate: NoiseCandidate) -> None:
        for layer in range(self.num_layers):
            active = candidate.layers is None or layer in candidate.layers
            for kv, tag, alpha, rms in (
                (0, "k", candidate.alpha_k, self.rms_k[layer]),
                (1, "v", candidate.alpha_v, self.rms_v[layer]),
            ):
                if not active or alpha == 0.0:
                    continue
                self.candidate_fields[layer, slot, kv].copy_(
                    self._field(candidate.seed, layer, tag).to(self.dtype) * (alpha * rms)
                )

    def _field(self, seed: int, layer: int, tag: str) -> torch.Tensor:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_mixed_seed(seed, layer, tag))
        return torch.randn(
            (self.prefix_length, self.num_kv_heads, self.head_dim),
            generator=generator,
            dtype=torch.float32,
        )

    def apply(
        self,
        layer: int,
        key: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor,
        candidate_slots: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add the candidate's prefix noise to one layer's flat K/V.

        ``key``/``value`` are vLLM's ``(num_tokens, num_kv_heads * head_dim)``
        tensors and ``positions`` the matching ``(num_tokens,)`` semantic
        positions. The gather is branch-free on purpose: no host sync and no
        Python-side condition, so the op is safe to capture in a CUDA graph.
        """
        if positions.ndim != 1 or positions.shape[0] != key.shape[0] or key.shape != value.shape:
            raise RuntimeError(
                f"flat KV/positions mismatch: key {tuple(key.shape)}, value {tuple(value.shape)}, "
                f"positions {tuple(positions.shape)}"
            )
        if candidate_slots is not None:
            if candidate_slots.ndim != 1 or candidate_slots.shape[0] != key.shape[0]:
                raise RuntimeError(
                    f"flat KV/candidate-slot mismatch: key {tuple(key.shape)}, "
                    f"candidate_slots {tuple(candidate_slots.shape)}"
                )
            if candidate_slots.dtype != torch.long:
                raise TypeError(f"candidate_slots must use torch.long, got {candidate_slots.dtype}")
            if candidate_slots.device != positions.device:
                raise RuntimeError(
                    f"candidate_slots are on {candidate_slots.device}, positions are on {positions.device}"
                )
            # The vLLM glue validates bounds before moving slots to CUDA. Keep
            # direct CPU use equally explicit without introducing a device sync
            # in every compiled attention layer.
            if candidate_slots.device.type == "cpu" and candidate_slots.numel():
                low = int(candidate_slots.min())
                high = int(candidate_slots.max())
                if low < 0 or high >= self.active_candidate_count:
                    raise IndexError(
                        f"candidate slots must be in [0, {self.active_candidate_count}), got [{low}, {high}]"
                    )
        heads, head_dim = self.num_kv_heads, self.head_dim
        index = positions.clamp(min=0, max=self.prefix_length - 1)
        # Exactly 1.0 or 0.0 in the model dtype, so masking is exact and
        # non-prefix positions are left bit-identical.
        keep = ((positions >= 0) & (positions < self.prefix_length)).to(self.dtype)[:, None, None]
        noised = []
        for states, kv in ((key, 0), (value, 1)):
            if candidate_slots is None:
                noise = self.candidate_fields[layer, 0, kv].index_select(0, index)
            else:
                noise = self.candidate_fields[layer, candidate_slots, kv, index]
            noise = noise * keep
            noised.append((states.view(-1, heads, head_dim) + noise).view(states.shape))
        return noised[0], noised[1]
