"""KV Thickets for single-device causal LMs with a uniform DynamicCache."""

import hashlib
from collections import Counter
from dataclasses import dataclass

import torch
from transformers import DynamicCache

ALPHAS = (0.01, 0.03, 0.05)


def _seed(key):
    digest = hashlib.blake2b(key.encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def perturb(clean, candidate_id, *, seed=20260924, normalize=False):
    """Return a new prefix. Layout: [layer, K/V, position, head, channel]."""
    if candidate_id < 0:
        raise ValueError("candidate_id must be nonnegative")
    alpha = ALPHAS[candidate_id % len(ALPHAS)]
    field_seed = _seed(f"randkv-cand:{seed}:{candidate_id}")
    result = torch.empty_like(clean)
    generator = torch.Generator(device="cpu")
    for layer, blocks in enumerate(clean):
        for stream, tag in enumerate(("k", "v")):
            block = blocks[stream]
            generator.manual_seed(_seed(f"randkv-v1:{field_seed}:{layer}:{tag}"))
            noise = torch.randn(block.shape, generator=generator, dtype=torch.float32, device="cpu")
            if normalize:
                noise /= noise.square().mean().sqrt()
            rms = block.double().square().mean().sqrt().item()
            result[layer, stream] = block + noise.to(block) * (alpha * rms)
    return result


def plurality(answers):
    """Vote over normalized answers, resolving tied counts lexicographically."""
    counts = Counter(a for a in answers if a)
    return min(counts, key=lambda a: (-counts[a], a), default="")


@dataclass(frozen=True)
class Selection:
    baseline: float
    scores: tuple[float, ...]
    selected: tuple[int, ...]

    @property
    def density(self):
        return sum(s > self.baseline for s in self.scores) / len(self.scores)


def search(evaluate, n=32, k=1):
    """evaluate(id) returns (score, nonempty fraction) on the same selection rows."""
    if not 1 <= k <= n:
        raise ValueError("expected 1 <= k <= n")
    baseline, _ = evaluate(None)
    metrics = [evaluate(i) for i in range(n)]
    ranked = sorted(range(n), key=lambda i: (-metrics[i][0], -metrics[i][1], i))
    return Selection(baseline, tuple(s for s, _ in metrics), tuple(ranked[:k]))


class Thicket:
    """Prefill once. Regenerate candidate fields by ID instead of storing the bank."""

    @torch.inference_mode()
    def __init__(self, model, prefix_ids, *, seed=20260924, normalize=False):
        self.model = model.eval()
        self.prefix = list(prefix_ids)
        if not self.prefix:
            raise ValueError("prefix must contain at least one token")
        self.seed, self.normalize = seed, normalize
        cache = DynamicCache()
        ids = torch.tensor([self.prefix], device=model.device)
        model(input_ids=ids, past_key_values=cache, use_cache=True)
        # Convert each [1, heads, positions, channels] stream to position-major.
        self.clean = torch.stack([
            torch.stack([x[0].transpose(0, 1) for x in cache[i][:2]])
            for i in range(len(cache))
        ]).cpu()

    def candidate(self, index):
        if index is None:
            return self.clean
        return perturb(self.clean, index, seed=self.seed, normalize=self.normalize)

    @torch.inference_mode()
    def generate(self, prompt_ids, candidates=(None,), *, max_new_tokens=64):
        """Decode one uncached suffix across experts. Return new token IDs per expert."""
        suffix = list(prompt_ids)
        if not suffix or not candidates:
            raise ValueError("provide a nonempty suffix and at least one candidate")
        batch = torch.stack([self.candidate(i) for i in candidates])
        cache = DynamicCache()
        for layer, blocks in enumerate(batch.unbind(dim=1)):
            keys, values = blocks.transpose(2, 3).to(self.model.device).unbind(dim=1)
            cache.update(keys, values, layer)
        # generate slices off the cached tokens but uses full IDs for logits processors.
        ids = torch.tensor([self.prefix + suffix] * len(candidates), device=self.model.device)
        output = self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=cache,
            max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
        )
        return output[:, ids.shape[1]:].tolist()
