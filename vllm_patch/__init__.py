"""Optional single-GPU vLLM hooks. Import before constructing an engine."""

import os

import torch


def load_v0(model_name, bank, candidate_ids, *, max_model_len=2048):
    """Load selected Thicket IDs into V0 slots in the order provided."""
    from kv_thickets import ALPHAS, _seed
    from .fields import NoiseCandidate, PrefixNoiseFields
    from .v0 import install

    if bank.normalize:
        raise ValueError("load_v0 expects the default unnormalized sampler")
    if len(candidate_ids) < 2:
        raise ValueError("provide at least two slots, optionally including None for P0")
    os.environ["VLLM_USE_V1"] = "0"
    config = bank.model.config
    layers, _, length, heads, dim = bank.clean.shape
    fields = PrefixNoiseFields(
        num_layers=layers, num_kv_heads=heads, head_dim=dim,
        prefix_length=length, candidate_capacity=len(candidate_ids),
        dtype=torch.bfloat16, device="cuda:0",
    )
    rms = bank.clean.double().square().mean(dim=(2, 3, 4)).sqrt()
    fields.set_rms(rms[:, 0].tolist(), rms[:, 1].tolist())
    candidates = []
    for index in candidate_ids:
        if index is None:
            candidates.append(None)
            continue
        if index < 0:
            raise ValueError("candidate_id must be nonnegative")
        alpha = ALPHAS[index % len(ALPHAS)]
        candidates.append(NoiseCandidate(_seed(f"randkv-cand:{bank.seed}:{index}"), alpha, alpha))
    fields.set_candidates(candidates)
    install(config.architectures[0], fields)
    from vllm import LLM

    return LLM(
        model=model_name, dtype="bfloat16", enable_prefix_caching=False,
        enforce_eager=True, max_model_len=max_model_len,
    )
