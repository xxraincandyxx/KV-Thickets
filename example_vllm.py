"""Select and batch KV experts on one GPU with vLLM 0.10.2 (V0)."""

import argparse
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="7 + 2 =", help="Held-out arithmetic prompt")
    parser.add_argument("--check-serial", action="store_true",
                        help="Compare batched token IDs with one request at a time")
    args = parser.parse_args()

    os.environ["VLLM_USE_V1"] = "0"
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("This example requires a CUDA GPU with native BF16 support.")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from kv_thickets import Thicket, plurality, search
    from vllm_patch import load_v0
    from vllm_patch.v0 import request_candidate_slots

    name = "Qwen/Qwen2.5-0.5B"
    tokenizer = AutoTokenizer.from_pretrained(name)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    # Calibrate on CPU once. Only vLLM holds GPU model weights.
    prefix = encode("1 + 2 = 3\n4 + 5 = 9\n")
    bank = Thicket(AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16), prefix)
    candidates = [None, *range(6)]  # Slot 0 is P0. Candidate i lives in slot i + 1.
    engine = load_v0(name, bank, candidates)
    del bank

    from vllm import SamplingParams
    params = SamplingParams(temperature=0, n=1, max_tokens=8, stop=["\n"])

    def generate(prompt, slots):
        suffix = encode(prompt)
        requests = [{"prompt_token_ids": prefix + suffix} for _ in slots]
        with request_candidate_slots(slots):
            outputs = engine.generate(requests, params, use_tqdm=False)
        return [output.outputs[0] for output in outputs]

    # Each selection call scores the clean prefix and all six experts together.
    rows = [("2 + 3 =", "5"), ("6 + 1 =", "7"), ("3 + 5 =", "8")]
    predictions = {candidate: [] for candidate in candidates}
    for prompt, _ in rows:
        outputs = generate(prompt, range(len(candidates)))
        for candidate, output in zip(candidates, outputs, strict=True):
            predictions[candidate].append(output.text.strip())

    def evaluate(candidate):
        answers = predictions[candidate]
        correct = sum(a == label for a, (_, label) in zip(answers, rows))
        return correct / len(rows), sum(map(bool, answers)) / len(rows)

    result = search(evaluate, n=len(candidates) - 1, k=3)
    print(f"Selection: P0={result.baseline:.1%}, density={result.density:.1%}")
    print(f"Selected IDs: {result.selected}")

    # Reuse the original slots, even if selection reordered the candidates.
    ids = [None, *result.selected]
    slots = [candidates.index(i) for i in ids]
    outputs = generate(args.prompt, slots)
    print(f"Prompt: {args.prompt}")
    for candidate, slot, output in zip(ids, slots, outputs, strict=True):
        label = "P0" if candidate is None else f"Expert {candidate}"
        print(f"  {label} (slot {slot}): {output.text.strip()!r}")
    print("Vote:", plurality([out.text.strip() for out in outputs[1:]]) or "(abstained)")

    if args.check_serial:
        for slot, batched in zip(slots, outputs, strict=True):
            single = generate(args.prompt, [slot])[0]
            if list(single.token_ids) != list(batched.token_ids):
                raise RuntimeError(f"Slot {slot}: serial {single.token_ids} != batch {batched.token_ids}")
        print("Serial check passed: all four token sequences match.")


if __name__ == "__main__":
    main()
