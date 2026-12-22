<h1 align="center">KV Thickets</h1>
<p align="center">
  <strong>Task Experts from Random Prefix-Cache Perturbations</strong>
</p>
<p align="center">
  Liyao Wu · Gutao Tao · Ruixuan Zhang · Daming Cao · Chonghan Liu<br>
  Jiahao Zheng · Chongyang Gao · Yiguo Qiao · Xu Yang
</p>
<p align="center">
  <img alt="ICLR 2027" src="https://img.shields.io/badge/ICLR-2027-0F766E?style=flat-square">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square">
  <img alt="Transformers 4.53.3" src="https://img.shields.io/badge/Transformers-4.53.3-6D5BD0?style=flat-square">
</p>
<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a> ·
  <a href="example.py">Transformers demo</a> ·
  <a href="example_vllm.py">vLLM demo</a> ·
  <a href="kv_thickets.py">Implementation</a> ·
  <a href="#vllm">vLLM</a> ·
  <a href="#citation">BibTeX</a>
</p>

**How many task experts can you find in a single prefix?** Across seven models
and seven tasks, one in three random KV perturbations beat the unperturbed
model on the selection set, on average.

KV Thickets caches a fixed prefix once, perturbs its keys and values, and keeps
the candidates that score best on labeled examples. Each expert can be recreated
from its ID and seed given the same prefix and model. All experts share the model
weights, so they can answer a new question in one batch.

| Search space | Expert density ↑ | Task score gain ↑ | Relative search time ↓ |
|:---|---:|---:|---:|
| **KV Thickets** · prefix cache | **33.40%** | +3.45 pts | **71.5%** |
| Neural Thickets · weights | 21.00% | **+5.15 pts** | 100% |

*Paper results across 49 model–task pairs. Density measures the fraction of candidates
that beat the clean baseline on selection rows. Score gains measure the selected
ensemble on separate evaluation rows. Time is summed over the full vLLM study.*

## Quick start

Run these commands from the repository root with Python 3.11 or later.

```bash
python -m pip install torch transformers==4.53.3
python example.py
```

The [arithmetic demo](example.py) downloads Qwen2.5-0.5B and runs on CUDA or CPU.
It scores six candidates, selects three, and asks them to solve `7 + 2` together.
The output includes the clean score (`P0`), expert density, selected IDs, and vote.

## Using your own task

Start with a causal language model and tokenized prefix. Supply an evaluator
that returns the task score and fraction of nonempty answers on a fixed set of
labeled examples. Use `None` for the clean cache.

```python
from kv_thickets import Thicket, plurality, search

bank = Thicket(model, prefix_ids)

def evaluate(candidate_id):
    answers = []
    for prompt_ids, _ in selection_rows:
        tokens = bank.generate(prompt_ids, [candidate_id])[0]
        answers.append(normalize(tokenizer.decode(tokens, skip_special_tokens=True)))
    correct = sum(a == label for a, (_, label) in zip(answers, selection_rows))
    return correct / len(answers), sum(map(bool, answers)) / len(answers)

result = search(evaluate, n=64, k=2)
outputs = bank.generate(new_prompt_ids, result.selected)
texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
prediction = plurality([normalize(text) for text in texts])
```

Pass only the tokens **after** the prefix. Use your task's answer extractor for
`normalize` and the same answer format for labels. Keep the new prompt out of
`selection_rows`.

<details>
<summary><strong>Sampling, ranking, and voting</strong></summary>

- **Sampling.** Candidate IDs cycle through scales of 0.01, 0.03, and 0.05.
  Each layer's keys and values get independent Gaussian noise scaled by their
  own RMS. The default seed is `20260924`.
- **Normalization.** The default follows the matched experiments. Set
  `Thicket(model, prefix_ids, normalize=True)` to rescale each noise block to
  unit RMS before applying the scale, as in the paper's equation.
- **Selection.** Higher scores win. Ties favor more nonempty answers, then
  lower candidate IDs.
- **Voting.** Empty answers abstain. Ties go to the lexicographically first
  answer. If every expert abstains, the result is an empty string.

</details>

## vLLM

The optional [vLLM patch](vllm_patch/) adds the perturbation after rotary
embeddings and before each layer writes its KV cache. It runs in process on
one GPU. The hooks affect the whole process, so start a fresh Python process
for each engine and load the patch before importing vLLM.

| Runtime | Entry point | Routing |
|---|---|---|
| vLLM 0.10.2 · V0 | [load_v0](vllm_patch/__init__.py) | One expert slot per request, including mixed batches |
| vLLM 0.28.0 · V1 | [v1.load_engine](vllm_patch/v1.py) | One field per batch for Qwen3 or Gemma 4 |

### Run multiple experts on one GPU

[example_vllm.py](example_vllm.py) runs Qwen2.5-0.5B on a single Linux CUDA
GPU with native BF16 support. Use a fresh Python 3.11 environment so vLLM
can install its own PyTorch and Transformers versions.

```bash
python3.11 -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install vllm==0.10.2
python example_vllm.py
```

1. **Calibrate.** Transformers measures the clean prefix on CPU. One vLLM
   engine holds the GPU weights and seven slots for P0 and six perturbations.
2. **Select.** Each of three labeled addition problems runs through all seven
   slots in one call. The demo prints baseline accuracy, density, and the top
   three candidate IDs.
3. **Predict.** A single `engine.generate` call sends the new question to P0
   and the three selected experts. The demo prints each answer. Only the
   three experts vote.

To try another question and check the batch against four individual requests, run

```bash
python example_vllm.py --prompt "12 + 7 =" --check-serial
```

The check compares generated token IDs for each slot and exits with an error
on a mismatch. Different experts can legitimately produce the same answer.

<details>
<summary><strong>How requests map to experts</strong></summary>

Slot 0 holds the clean prefix. Candidate 4 lives in slot 5 even if it ranks
first. For example, selected IDs `(4, 0, 2)` give the following batch.

```python
slots = [0, 5, 1, 3]
requests = [{"prompt_token_ids": prefix + encode("7 + 2 =")} for _ in slots]
with request_candidate_slots(slots):
    outputs = engine.generate(requests, params, use_tqdm=False)
```

The patch binds slots to request IDs so routing survives scheduler reordering.
Use one slot per request and `n=1`. Automatic prefix caching is disabled to
prevent different experts from sharing the same cached states. The hook adds
noise during prefill, while the Transformers demo edits a completed cache.
Selection and inference both use V0 in this example.

</details>

<details>
<summary><strong>V1 and mixed layer shapes</strong></summary>

Use a separate V1 environment with a local checkpoint. Supply a BF16 additive
field shaped `[layers, 2, prefix_length, max_kv_heads, max_head_dim]`. Pad unused
heads and channels with zeros for layers with smaller dimensions.

```python
from vllm_patch.v1 import load_engine

engine, fields = load_engine(model_path, len(prefix_ids))
from vllm import SamplingParams

fields.set_raw_delta(delta)
request = {"prompt_token_ids": prefix_ids + prompt_ids}
outputs = engine.generate([request], SamplingParams(temperature=0, max_tokens=64))
print(outputs[0].outputs[0].text)
fields.set_candidate(None)  # restore P0
```

</details>

The benchmark harness and weight-space baseline are outside this repository.

## Citation

*Accepted to ICLR 2027 (to appear). Submitted to arXiv and currently under review.*

```bibtex
@inproceedings{wu2027kvthickets,
  title     = {{KV} Thickets: Task Experts from Random Prefix-Cache Perturbations},
  author    = {Wu, Liyao and Tao, Gutao and Zhang, Ruixuan and Cao, Daming and
               Liu, Chonghan and Zheng, Jiahao and Gao, Chongyang and Qiao, Yiguo and Yang, Xu},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  note      = {Accepted to ICLR 2027 (to appear); submitted to arXiv, under review}
}
```
