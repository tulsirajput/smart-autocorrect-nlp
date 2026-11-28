"""Explainable hybrid spell checker."""
from dataclasses import dataclass
from math import log1p
from pathlib import Path
import re

from rapidfuzz import process, fuzz

from .corpus import build_statistics, load_corpus, tokenize
from .similarity import jaccard_similarity

@dataclass
class Suggestion:
    word: str
    score: float
    edit_similarity: float
    jaccard_similarity: float
    frequency_score: float
    context_score: float

class SpellChecker:
    def __init__(self, corpus_path: str | Path, candidate_limit: int = 100):
        text = load_corpus(corpus_path)
        self.word_counts, self.bigram_counts = build_statistics(text)
        self.vocabulary = sorted(self.word_counts)
        if not self.vocabulary:
            raise ValueError("The corpus contains no valid words.")
        self.total_words = sum(self.word_counts.values())
        self.max_frequency = max(self.word_counts.values())
        self.candidate_limit = candidate_limit
        self._vocabulary_set = set(self.vocabulary)

    def is_known(self, word: str) -> bool:
        return word.lower() in self._vocabulary_set

    def _context_score(self, candidate: str, previous: str | None,
                       following: str | None) -> float:
        """Return a smoothed, normalized local bigram compatibility score."""
        scores = []
        if previous:
            row = self.bigram_counts.get(previous.lower(), {})
            count = row.get(candidate, 0)
            total = sum(row.values())
            scores.append((count + 1) / (total + len(self.vocabulary)))
        if following:
            row = self.bigram_counts.get(candidate, {})
            count = row.get(following.lower(), 0)
            total = sum(row.values())
            scores.append((count + 1) / (total + len(self.vocabulary)))
        if not scores:
            return 0.0
        # Convert tiny probabilities to a stable 0..1 score for ranking.
        return sum(scores) / len(scores)

    def suggest(self, word: str, previous: str | None = None,
                following: str | None = None, top_k: int = 5) -> list[Suggestion]:
        query = word.lower().strip()
        if not query or top_k <= 0:
            return []
        if query in self._vocabulary_set:
            return []

        matches = process.extract(
            query, self.vocabulary, scorer=fuzz.ratio,
            limit=self.candidate_limit
        )
        suggestions = []
        for candidate, ratio, _ in matches:
            edit_sim = ratio / 100.0
            jac = jaccard_similarity(query, candidate)
            freq = log1p(self.word_counts[candidate]) / log1p(self.max_frequency)
            context = self._context_score(candidate, previous, following)
            # Context is a weak feature when the local corpus is small.
            score = (0.50 * edit_sim + 0.20 * jac +
                     0.15 * freq + 0.15 * context)
            suggestions.append(Suggestion(
                candidate, score, edit_sim, jac, freq, context
            ))
        suggestions.sort(key=lambda item: item.score, reverse=True)
        return suggestions[:top_k]

    def correct_text(self, text: str, top_k: int = 5):
        """Return (corrected_text, per-token suggestions).

        Only out-of-vocabulary alphabetic tokens are replaced. Punctuation and
        whitespace are retained. The first suggestion is applied automatically.
        """
        token_matches = list(re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)?", text))
        replacements = []
        all_suggestions = {}
        words = [m.group(0).lower() for m in token_matches]

        for i, match in enumerate(token_matches):
            original = match.group(0)
            lower = original.lower()
            if self.is_known(lower):
                continue
            previous = words[i - 1] if i > 0 else None
            following = words[i + 1] if i + 1 < len(words) else None
            ranked = self.suggest(lower, previous, following, top_k=top_k)
            if not ranked:
                continue
            chosen = ranked[0].word
            if original.istitle():
                chosen = chosen.capitalize()
            elif original.isupper():
                chosen = chosen.upper()
            replacements.append((match.start(), match.end(), chosen))
            all_suggestions[original] = ranked

        corrected = text
        for start, end, replacement in reversed(replacements):
            corrected = corrected[:start] + replacement + corrected[end:]
        return corrected, all_suggestions
