"""Small end-to-end example using a public Qwen checkpoint."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kv_thickets import Thicket, plurality, search


def main():
    name = "Qwen/Qwen2.5-0.5B"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto")
    if torch.cuda.is_available():
        model.cuda()

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    bank = Thicket(model, encode("1 + 2 = 3\n4 + 5 = 9\n"))
    rows = [("2 + 3 =", "5"), ("6 + 1 =", "7"), ("3 + 5 =", "8")]

    def answers(prompt, ids):
        tokens = bank.generate(encode(prompt), ids, max_new_tokens=6)
        texts = tokenizer.batch_decode(tokens, skip_special_tokens=True)
        return [text.partition("\n")[0].strip() for text in texts]

    def evaluate(index):
        predictions = [answers(prompt, [index])[0] for prompt, _ in rows]
        correct = sum(a == label for a, (_, label) in zip(predictions, rows))
        return correct / len(rows), sum(map(bool, predictions)) / len(rows)

    result = search(evaluate, n=6, k=3)
    print("P0:", result.baseline, "Density:", result.density, "Experts:", result.selected)
    print("7 + 2 =", plurality(answers("7 + 2 =", result.selected)))


if __name__ == "__main__":
    main()
