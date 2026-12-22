"""Install prefix-local additive KV noise into an in-process vLLM engine.

The attention and position hooks implement the injection point. Candidate
interleaving adds two opt-in hooks on vLLM 0.10.2's V0 request/runner path:

* ``<Arch>ForCausalLM.forward(input_ids, positions, ...)`` -- the semantic
  positions of every token in the batch, recorded once per forward pass and
  shared by all layers, exactly as the transformers patch does.
* ``vllm.attention.layer.Attention.forward(query, key, value, ...)`` -- the
  post-rotary K/V for one layer in flat ``(num_tokens, hidden)`` form, called
  immediately before the paged-cache write, so the perturbed K/V is what gets
  cached *and* what the current tokens attend to. That matches the transformers
  patch, which injects after ``apply_rotary_pos_emb`` and before
  ``past_key_value.update``.

The engine must run in the calling process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)
because live field and request-slot tensors are module state; :func:`install`
sets that for you and must be called before the engine is constructed.
"""

from __future__ import annotations

import importlib
import os
from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

from .fields import PrefixNoiseFields, layer_index_from_name

# vLLM serves Mistral with its Llama implementation, so the causal-LM class to
# hook is not always named after the checkpoint's architecture.
CAUSAL_LM_MODULES = {
    "Qwen2ForCausalLM": ("vllm.model_executor.models.qwen2", "Qwen2ForCausalLM"),
    "Qwen3ForCausalLM": ("vllm.model_executor.models.qwen3", "Qwen3ForCausalLM"),
    "LlamaForCausalLM": ("vllm.model_executor.models.llama", "LlamaForCausalLM"),
    "MistralForCausalLM": ("vllm.model_executor.models.llama", "LlamaForCausalLM"),
    # Text-only Gemma 3 (QK-norm, 5:1 sliding-window attention): the attention
    # hook is architecture-generic, and the SWA masking lives below the K/V
    # injection point, so only the position hook needs the class.
    "Gemma3ForCausalLM": ("vllm.model_executor.models.gemma3", "Gemma3ForCausalLM"),
}


@dataclass
class _PatchState:
    fields: PrefixNoiseFields
    positions: torch.Tensor | None = None
    token_candidate_slots: torch.Tensor | None = None
    candidate_slot_buffers: dict[tuple[torch.device, tuple[int, ...]], torch.Tensor] = field(
        default_factory=dict
    )
    request_candidate_slots: dict[str, int] = field(default_factory=dict)
    pending_candidate_slots: deque[int] | None = None
    context_request_ids: list[str] = field(default_factory=list)
    persistent_request_slots: bool = False


_STATE: _PatchState | None = None


def _persistent_candidate_slot_buffer(
    state: _PatchState, reference: torch.Tensor
) -> torch.Tensor:
    """Return stable slot storage for one padded V0 token shape."""
    if reference.ndim != 1:
        raise RuntimeError("candidate-slot batching requires flat V0 positions")
    key = (reference.device, tuple(reference.shape))
    buffer = state.candidate_slot_buffers.get(key)
    if buffer is None:
        buffer = torch.zeros(reference.shape, dtype=torch.long, device=reference.device)
        state.candidate_slot_buffers[key] = buffer
    return buffer


@contextmanager
def request_candidate_slots(candidate_slots: Sequence[int]) -> Iterator[None]:
    """Bind submitted vLLM requests to candidate slots for one generate call.

    ``LLM.generate`` creates opaque request IDs before the scheduler is free to
    reorder requests. The engine hook consumes this queue at that exact point;
    the model-runner hook later expands the resulting ID mapping by query
    length in the scheduler's actual order.
    """
    state = _STATE
    if state is None or state.fields.candidate_capacity <= 1:
        raise RuntimeError("candidate-slot batching was not installed; build fields with candidate_capacity > 1")
    if state.pending_candidate_slots is not None:
        raise RuntimeError("candidate-slot request contexts cannot be nested")
    if state.persistent_request_slots:
        raise RuntimeError("candidate-slot generate context cannot overlap persistent request routing")
    slots = [int(slot) for slot in candidate_slots]
    if not slots:
        raise ValueError("at least one request candidate slot is required")
    low, high = min(slots), max(slots)
    if low < 0 or high >= state.fields.active_candidate_count:
        raise IndexError(
            f"request candidate slots must be in [0, {state.fields.active_candidate_count}), "
            f"got [{low}, {high}]"
        )
    state.pending_candidate_slots = deque(slots)
    state.context_request_ids.clear()
    failed = False
    remaining = 0
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        if state.pending_candidate_slots is not None:
            remaining = len(state.pending_candidate_slots)
        for request_id in state.context_request_ids:
            state.request_candidate_slots.pop(request_id, None)
        state.context_request_ids.clear()
        state.pending_candidate_slots = None
        state.token_candidate_slots = None
        if remaining and not failed:
            raise RuntimeError(f"vLLM consumed {len(slots) - remaining} of {len(slots)} candidate-slot assignments")


@contextmanager
def persistent_request_slots() -> Iterator[None]:
    """Keep request-to-slot bindings across V0 scheduler steps.

    A service registers each request before ``LLMEngine.add_request`` and
    releases it on completion, cancellation, or failed admission.  The
    context fails closed on unmapped scheduled requests and leaked bindings.
    """
    state = _STATE
    if state is None or state.fields.candidate_capacity <= 1:
        raise RuntimeError("persistent candidate-slot routing requires installed fields with capacity > 1")
    if state.persistent_request_slots or state.pending_candidate_slots is not None:
        raise RuntimeError("candidate-slot routing contexts cannot overlap")
    if state.request_candidate_slots:
        raise RuntimeError("candidate-slot request bindings must be empty before persistent routing")
    state.persistent_request_slots = True
    try:
        yield
    finally:
        leaked = tuple(state.request_candidate_slots)
        state.request_candidate_slots.clear()
        state.persistent_request_slots = False
        state.token_candidate_slots = None
        if leaked:
            raise RuntimeError(f"persistent candidate-slot routing leaked requests: {leaked}")


def register_request_slot(request_id: str, slot: int) -> None:
    """Bind an admitted service request to one immutable field slot."""
    state = _STATE
    if state is None or not state.persistent_request_slots:
        raise RuntimeError("persistent candidate-slot routing is not active")
    if not request_id or request_id in state.request_candidate_slots:
        raise ValueError(f"empty or duplicate vLLM request id {request_id!r}")
    slot = int(slot)
    if not 0 <= slot < state.fields.active_candidate_count:
        raise IndexError(f"request candidate slot must be in [0, {state.fields.active_candidate_count}), got {slot}")
    state.request_candidate_slots[request_id] = slot


def unregister_request_slot(request_id: str) -> None:
    """Release the binding after completion, abort, or failed admission."""
    state = _STATE
    if state is None or not state.persistent_request_slots:
        raise RuntimeError("persistent candidate-slot routing is not active")
    if request_id not in state.request_candidate_slots:
        raise KeyError(f"unknown vLLM request id {request_id!r}")
    del state.request_candidate_slots[request_id]


def _bind_layer_index(layer: Any, fields: PrefixNoiseFields) -> None:
    """Resolve and validate one attention layer's identity at construction time.

    Nothing about the layer may be discovered inside ``forward``: vLLM compiles
    that region, and torch.compile rejects Python state mutated during a traced
    forward when CUDA graphs are in play. Resolving here also means a geometry
    mismatch aborts engine startup instead of the first batch.
    """
    name = getattr(layer, "layer_name", None)
    if name is None:
        layer._randkv_layer_index = None
        return
    try:
        index = layer_index_from_name(name)
    except ValueError:
        # Attention modules outside the decoder stack are left alone.
        layer._randkv_layer_index = None
        return
    if index >= fields.num_layers:
        raise RuntimeError(f"layer {name} exceeds the configured {fields.num_layers} noise layers")
    if layer.num_kv_heads != fields.num_kv_heads or layer.head_size != fields.head_dim:
        raise RuntimeError(
            f"layer {name} has geometry ({layer.num_kv_heads}, {layer.head_size}); "
            f"noise fields were built for ({fields.num_kv_heads}, {fields.head_dim})"
        )
    layer._randkv_layer_index = index


def install(architecture: str, fields: PrefixNoiseFields) -> PrefixNoiseFields:
    """Patch vLLM in this process and return the live noise fields.

    Must be called before the engine is constructed. Repeated calls rebind the
    fields instead of stacking wrappers.
    """
    global _STATE
    if architecture not in CAUSAL_LM_MODULES:
        raise ValueError(f"unsupported architecture {architecture!r}; supported: {sorted(CAUSAL_LM_MODULES)}")
    # The candidate lives in this module's state, so the engine core has to run
    # here rather than in a worker subprocess.
    os.environ["VLLM_USE_V1"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    _STATE = _PatchState(fields=fields)
    _install_position_hook(architecture)
    if fields.candidate_capacity > 1:
        _install_request_slot_hooks()

    layer_module = importlib.import_module("vllm.attention.layer")
    attention = layer_module.Attention
    original_forward = attention.forward
    if getattr(original_forward, "_randkv_attention_hook", False):
        # Already wrapped in this process; rebinding the state is enough and
        # re-wrapping would apply the noise twice.
        return fields

    original_init = attention.__init__

    def init_with_randkv(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        state = _STATE
        if state is not None:
            _bind_layer_index(self, state.fields)

    def forward_with_randkv(self: Any, query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
        state = _STATE
        index = getattr(self, "_randkv_layer_index", None)
        if state is not None and index is not None and key is not None and value is not None:
            positions = state.positions
            if positions is None:
                raise RuntimeError("attention ran without recorded positions; the position hook is missing")
            if positions.shape[0] != key.shape[0]:
                raise RuntimeError(
                    f"recorded {positions.shape[0]} positions for {key.shape[0]} KV tokens in {self.layer_name}"
                )
            key, value = state.fields.apply(
                index, key, value, positions, candidate_slots=state.token_candidate_slots
            )
        return original_forward(self, query, key, value, *args, **kwargs)

    init_with_randkv._randkv_original = original_init  # type: ignore[attr-defined]
    forward_with_randkv._randkv_attention_hook = True  # type: ignore[attr-defined]
    forward_with_randkv._randkv_original = original_forward  # type: ignore[attr-defined]
    attention.__init__ = init_with_randkv
    attention.forward = forward_with_randkv
    return fields


def _install_request_slot_hooks() -> None:
    """Install opt-in request-ID and V0 model-runner slot propagation."""
    try:
        engine_module = importlib.import_module("vllm.engine.llm_engine")
        runner_module = importlib.import_module("vllm.worker.model_runner")
    except ImportError as exc:
        raise RuntimeError("candidate-slot batching requires vLLM's V0 LLMEngine and ModelRunner") from exc

    llm_engine = engine_module.LLMEngine
    original_add_request = llm_engine.add_request
    if not getattr(original_add_request, "_randkv_request_slot_hook", False):

        def add_request_with_randkv(self: Any, request_id: str, *args: Any, **kwargs: Any) -> Any:
            state = _STATE
            slot: int | None = None
            if state is not None and state.persistent_request_slots:
                if request_id not in state.request_candidate_slots:
                    raise RuntimeError(f"vLLM admitted unmapped request {request_id!r} in persistent routing")
            if state is not None and state.pending_candidate_slots is not None:
                if not state.pending_candidate_slots:
                    raise RuntimeError("vLLM submitted more requests than candidate-slot assignments")
                if request_id in state.request_candidate_slots:
                    raise RuntimeError(f"duplicate vLLM request id {request_id!r} in candidate-slot batch")
                slot = state.pending_candidate_slots.popleft()
                state.request_candidate_slots[request_id] = slot
                state.context_request_ids.append(request_id)
            try:
                return original_add_request(self, request_id, *args, **kwargs)
            except BaseException:
                if state is not None and slot is not None:
                    state.request_candidate_slots.pop(request_id, None)
                    state.context_request_ids.remove(request_id)
                    state.pending_candidate_slots.appendleft(slot)
                raise

        add_request_with_randkv._randkv_request_slot_hook = True  # type: ignore[attr-defined]
        add_request_with_randkv._randkv_original = original_add_request  # type: ignore[attr-defined]
        llm_engine.add_request = add_request_with_randkv

    model_runner = runner_module.ModelRunner
    graph_runner = runner_module.CUDAGraphRunner
    original_capture = graph_runner.capture
    if not getattr(original_capture, "_randkv_candidate_slot_hook", False):

        def capture_with_randkv(self: Any, *args: Any, **kwargs: Any) -> Any:
            positions = kwargs.get("positions")
            if positions is None and len(args) >= 3:
                positions = args[2]
            state = _STATE
            if state is None or state.fields.candidate_capacity <= 1:
                return original_capture(self, *args, **kwargs)
            if positions is None or positions.ndim != 1:
                raise RuntimeError("candidate-slot CUDA graphs require flat V0 positions")
            # This exact storage is referenced by the captured gather kernels.
            # Each replay wrapper refreshes it in place from the scheduler step.
            persistent_slots = _persistent_candidate_slot_buffer(state, positions)
            # vLLM captures under inference mode, so this may be an inference
            # tensor. PyTorch permits later in-place refreshes only while
            # inference mode is active, even though the storage stays stable.
            with torch.inference_mode():
                persistent_slots.zero_()
            previous_slots = state.token_candidate_slots
            state.token_candidate_slots = persistent_slots
            try:
                result = original_capture(self, *args, **kwargs)
            finally:
                state.token_candidate_slots = previous_slots
            self._randkv_candidate_slots = persistent_slots
            return result

        capture_with_randkv._randkv_candidate_slot_hook = True  # type: ignore[attr-defined]
        capture_with_randkv._randkv_original = original_capture  # type: ignore[attr-defined]
        graph_runner.capture = capture_with_randkv

    original_graph_forward = graph_runner.forward
    if not getattr(original_graph_forward, "_randkv_candidate_slot_hook", False):

        def graph_forward_with_randkv(self: Any, *args: Any, **kwargs: Any) -> Any:
            persistent_slots = getattr(self, "_randkv_candidate_slots", None)
            if persistent_slots is not None:
                state = _STATE
                source_slots = None if state is None else state.token_candidate_slots
                if source_slots is None:
                    with torch.inference_mode():
                        persistent_slots.zero_()
                else:
                    if source_slots.shape != persistent_slots.shape:
                        raise RuntimeError(
                            f"scheduler candidate slots {tuple(source_slots.shape)} do not match "
                            f"captured graph slots {tuple(persistent_slots.shape)}"
                        )
                    if source_slots.device != persistent_slots.device:
                        raise RuntimeError(
                            f"scheduler candidate slots are on {source_slots.device}, "
                            f"captured graph slots are on {persistent_slots.device}"
                        )
                    if source_slots is not persistent_slots:
                        with torch.inference_mode():
                            persistent_slots.copy_(source_slots, non_blocking=True)
            return original_graph_forward(self, *args, **kwargs)

        graph_forward_with_randkv._randkv_candidate_slot_hook = True  # type: ignore[attr-defined]
        graph_forward_with_randkv._randkv_original = original_graph_forward  # type: ignore[attr-defined]
        graph_runner.forward = graph_forward_with_randkv

    original_prepare = model_runner.prepare_model_input
    if getattr(original_prepare, "_randkv_candidate_slot_hook", False):
        return

    def prepare_model_input_with_randkv(
        self: Any,
        seq_group_metadata_list: Sequence[Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        model_input = original_prepare(self, seq_group_metadata_list, *args, **kwargs)
        state = _STATE
        if state is None:
            return model_input
        if state.pending_candidate_slots is None and not state.persistent_request_slots:
            # A multi-slot engine may also run
            # serial requests.  Bind every ordinary token to
            # slot zero explicitly: the persistent CUDA-graph buffer may
            # otherwise retain slot IDs from the preceding C>1 generation,
            # and the position hook would reattach those stale IDs.
            positions = model_input.input_positions
            if positions is None or positions.ndim != 1:
                raise RuntimeError("candidate-slot batching requires flat V0 input_positions")
            slot_tensor = _persistent_candidate_slot_buffer(state, positions)
            with torch.inference_mode():
                slot_tensor.zero_()
            state.token_candidate_slots = slot_tensor
            return model_input

        query_lens = list(model_input.query_lens or ())
        if len(query_lens) != len(seq_group_metadata_list):
            raise RuntimeError(
                "candidate-slot batching requires one sequence per request (SamplingParams n=1): "
                f"got {len(query_lens)} query lengths for {len(seq_group_metadata_list)} requests"
            )
        expanded: list[int] = []
        for metadata, query_len in zip(seq_group_metadata_list, query_lens, strict=True):
            request_id = metadata.request_id
            if request_id not in state.request_candidate_slots:
                raise RuntimeError(f"vLLM scheduled unmapped request {request_id!r} in a candidate-slot batch")
            if len(metadata.seq_data) != 1:
                raise RuntimeError(
                    f"candidate-slot batching requires n=1; request {request_id!r} "
                    f"has {len(metadata.seq_data)} sequences"
                )
            expanded.extend([state.request_candidate_slots[request_id]] * int(query_len))

        positions = model_input.input_positions
        if positions is None or positions.ndim != 1:
            raise RuntimeError("candidate-slot batching requires flat V0 input_positions")
        if len(expanded) > positions.shape[0]:
            raise RuntimeError(
                f"expanded {len(expanded)} candidate slots for only {positions.shape[0]} model tokens"
            )
        slot_tensor = _persistent_candidate_slot_buffer(state, positions)
        with torch.inference_mode():
            slot_tensor.zero_()
            if expanded:
                slot_tensor[: len(expanded)].copy_(
                    torch.tensor(expanded, dtype=torch.long, device=positions.device)
                )
        state.token_candidate_slots = slot_tensor
        return model_input

    prepare_model_input_with_randkv._randkv_candidate_slot_hook = True  # type: ignore[attr-defined]
    prepare_model_input_with_randkv._randkv_original = original_prepare  # type: ignore[attr-defined]
    model_runner.prepare_model_input = prepare_model_input_with_randkv


def _install_position_hook(architecture: str) -> None:
    module_name, class_name = CAUSAL_LM_MODULES[architecture]
    causal_lm = getattr(importlib.import_module(module_name), class_name)
    original_forward = causal_lm.forward
    if getattr(original_forward, "_randkv_position_hook", False):
        return

    def forward_recording_positions(self: Any, *args: Any, **kwargs: Any) -> Any:
        positions = kwargs.get("positions")
        if positions is None and len(args) >= 2:
            positions = args[1]
        if positions is None:
            raise RuntimeError("could not recover positions from the vLLM model forward")
        state = _STATE
        if state is not None:
            state.positions = positions
            if state.fields.candidate_capacity > 1:
                # Profiling and graph-capture warmups do not pass through
                # ModelRunner.prepare_model_input. Keeping stable slot-zero
                # storage active here ensures the compiled graph always
                # contains the candidate-axis gather before requests arrive.
                state.token_candidate_slots = _persistent_candidate_slot_buffer(state, positions)
        return original_forward(self, *args, **kwargs)

    forward_recording_positions._randkv_position_hook = True  # type: ignore[attr-defined]
    forward_recording_positions._randkv_original = original_forward  # type: ignore[attr-defined]
    causal_lm.forward = forward_recording_positions
