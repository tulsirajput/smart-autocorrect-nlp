from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.autocorrect import SpellChecker
from src.autocorrect.similarity import jaccard_similarity

CORPUS = ROOT / "data" / "sample_corpus.txt"

def test_jaccard_identical_words():
    assert jaccard_similarity("hello", "hello") == 1.0

def test_jaccard_different_words_is_bounded():
    score = jaccard_similarity("hello", "world")
    assert 0.0 <= score <= 1.0

def test_known_word_has_no_suggestions():
    checker = SpellChecker(CORPUS)
    assert checker.suggest("machine") == []

def test_unknown_word_returns_ranked_suggestions():
    checker = SpellChecker(CORPUS)
    results = checker.suggest("machne", top_k=5)
    assert 0 < len(results) <= 5
    assert results == sorted(results, key=lambda x: x.score, reverse=True)

def test_sentence_correction_preserves_punctuation():
    checker = SpellChecker(CORPUS)
    corrected, _ = checker.correct_text("Ths is a smple sentnce.")
    assert corrected.endswith(".")
    assert corrected[0].isupper()
