"""Character-level similarity helpers."""
def character_ngrams(word: str, n: int = 2) -> set[str]:
    if len(word) < n:
        return {word} if word else set()
    return {word[i:i+n] for i in range(len(word) - n + 1)}

def jaccard_similarity(a: str, b: str, n: int = 2) -> float:
    a_grams = character_ngrams(a, n)
    b_grams = character_ngrams(b, n)
    union = a_grams | b_grams
    if not union:
        return 1.0
    return len(a_grams & b_grams) / len(union)
