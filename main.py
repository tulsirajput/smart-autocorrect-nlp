import argparse
from pathlib import Path
from src.autocorrect import SpellChecker

def main():
    parser = argparse.ArgumentParser(description="Suggest spelling corrections.")
    parser.add_argument("text", help="Sentence or word to check")
    parser.add_argument("--corpus", default=str(Path(__file__).parent / "data" / "sample_corpus.txt"))
    args = parser.parse_args()

    checker = SpellChecker(args.corpus)
    corrected, details = checker.correct_text(args.text)
    print(f"Input:     {args.text}")
    print(f"Suggested: {corrected}")
    for original, candidates in details.items():
        print(f"\n{original}:")
        for item in candidates:
            print(f"  {item.word:20} score={item.score:.4f}")

if __name__ == "__main__":
    main()
