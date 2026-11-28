"""Corpus loading and simple vocabulary / bigram statistics."""
from collections import Counter, defaultdict
from pathlib import Path
import re

TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]

def load_corpus(path: str | Path) -> str:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}")
    return path.read_text(encoding="utf-8")

def build_statistics(text: str):
    tokens = tokenize(text)
    word_counts = Counter(tokens)
    bigram_counts = defaultdict(Counter)
    for left, right in zip(tokens, tokens[1:]):
        bigram_counts[left][right] += 1
    return word_counts, bigram_counts
