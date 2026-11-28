# Smart Autocorrect & Spell Correction System

A lightweight, explainable English spell-correction application built with Python and traditional NLP. It combines edit-distance similarity, character-bigram Jaccard similarity, corpus word frequency, and optional local bigram context to rank correction candidates.

> This is an educational NLP project, not a production-grade keyboard or a substitute for professional proofreading.

## Features

- Word-level spell checking against a corpus-derived vocabulary
- Candidate generation with RapidFuzz edit-distance similarity
- Hybrid ranking using edit similarity, character-bigram Jaccard similarity, word frequency, and optional neighboring-word context
- Top-k suggestions with component scores for explainability
- Sentence correction that preserves basic capitalization and punctuation
- Streamlit web interface and command-line usage
- Evaluation script reporting Top-1 accuracy, Top-5 accuracy, mean reciprocal rank (MRR), and latency
- Pytest unit tests

## Project structure

```text
smart-autocorrect-nlp/
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── data/
│   └── sample_corpus.txt
├── src/
│   └── autocorrect/
│       ├── __init__.py
│       ├── corpus.py
│       ├── similarity.py
│       └── spellchecker.py
├── scripts/
│   └── evaluate.py
└── tests/
    └── test_spellchecker.py
```

## 1. Setup

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/<YOUR-USERNAME>/smart-autocorrect-nlp.git
cd smart-autocorrect-nlp

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 2. Run the application

Start the Streamlit interface:

```bash
streamlit run app.py
```

Or use the command line:

```bash
python main.py "Ths is a smple sentnce."
```

## 3. How it works

1. **Corpus processing:** the application tokenizes `data/sample_corpus.txt`, builds a vocabulary, counts word frequencies, and records adjacent-word counts.
2. **Candidate generation:** for an out-of-vocabulary token, RapidFuzz retrieves a shortlist of similar vocabulary words using normalized Levenshtein similarity.
3. **Similarity features:** each candidate receives an edit-similarity score and a character-bigram Jaccard score.
4. **Frequency feature:** more frequent words in the training corpus receive a modest prior.
5. **Context feature:** when neighboring words are available, bigram counts estimate whether a candidate fits the local context.
6. **Ranking:** the weighted features are combined into a transparent score. The weights are configurable in `src/autocorrect/spellchecker.py`.

The current default score is:

```text
score = 0.50 * edit_similarity
      + 0.20 * jaccard_similarity
      + 0.15 * frequency_score
      + 0.15 * context_score
```

These weights are starting heuristics, not learned model parameters. They should be tuned on a held-out validation set before making performance claims.

## 4. Add a larger corpus

The included corpus is intentionally small and only supports a quick demonstration. For meaningful evaluation, add a substantially larger, legally usable English corpus to `data/` and point the application to it.

For reproducible experiments:
- document the corpus name, version, source URL, and license;
- keep train, validation, and test data separate;
- do not evaluate on the same text used to build the vocabulary and language model;
- consider domain-specific vocabulary if targeting medical, legal, or technical text.

## 5. Evaluate

Run:

```bash
python scripts/evaluate.py
```

The script creates synthetic character-level errors from a small demonstration set and reports:
- **Top-1 accuracy:** correct target is ranked first;
- **Top-5 accuracy:** correct target appears in the first five candidates;
- **MRR:** reciprocal rank of the correct target, averaged across examples;
- **Average latency:** average suggestion-generation time.

The bundled evaluation examples are a smoke test only. They are not a statistically representative benchmark. Use a larger held-out typo dataset for resume-grade metrics.

## 6. Tests

```bash
pytest -q
```

## Limitations and next steps

- The demo corpus is small; vocabulary coverage and ranking quality are limited.
- Unknown proper nouns, abbreviations, code identifiers, and domain terms may be flagged.
- Context uses a simple bigram model and cannot understand sentence meaning like a transformer language model.
- The current sentence corrector proposes replacements but does not perform grammar correction.
- Candidate retrieval still searches the vocabulary; for very large vocabularies, consider SymSpell, a BK-tree, or a trie-based index.
- The heuristic weights need validation-set tuning.

Suggested extensions:
1. Add a larger licensed corpus and a standard benchmark dataset.
2. Compare Jaccard, Levenshtein, SymSpell, and a hybrid ranker.
3. Add keyboard-neighbor typo modelling.
4. Add a confusion matrix by error type and confidence thresholds.
5. Add FastAPI endpoints and Docker deployment.
6. Explore transformer-based contextual spell correction as a separate baseline.

## Tech stack

Python, NLTK-style tokenization with regular expressions, RapidFuzz, Streamlit, pytest.

## License

MIT. See `LICENSE` if you choose to add one. Check the licenses of any external corpus before redistributing it.
