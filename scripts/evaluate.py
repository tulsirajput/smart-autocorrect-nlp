"""Small demonstration evaluation; replace examples with a held-out benchmark."""
from pathlib import Path
from time import perf_counter
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.autocorrect import SpellChecker

EXAMPLES = [
    ("machne", "machine"),
    ("learnng", "learning"),
    ("langauge", "language"),
    ("progrming", "programming"),
    ("scince", "science"),
    ("computr", "computer"),
    ("importnt", "important"),
    ("developmnt", "development"),
]

def main():
    checker = SpellChecker(ROOT / "data" / "sample_corpus.txt")
    top1 = top5 = reciprocal_ranks = 0
    latencies = []

    for typo, target in EXAMPLES:
        start = perf_counter()
        results = checker.suggest(typo, top_k=5)
        latencies.append((perf_counter() - start) * 1000)
        ranked = [r.word for r in results]
        if ranked and ranked[0] == target:
            top1 += 1
        if target in ranked:
            top5 += 1
            reciprocal_ranks += 1 / (ranked.index(target) + 1)

    n = len(EXAMPLES)
    print(f"Examples:          {n}")
    print(f"Top-1 accuracy:    {top1/n:.3f}")
    print(f"Top-5 accuracy:    {top5/n:.3f}")
    print(f"MRR:               {reciprocal_ranks/n:.3f}")
    print(f"Avg latency:       {sum(latencies)/n:.3f} ms")
    print("\nWarning: this tiny demonstration set is not a reliable benchmark.")

if __name__ == "__main__":
    main()
