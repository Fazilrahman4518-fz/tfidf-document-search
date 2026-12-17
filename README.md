# TF-IDF document search

A dependency-free Python search engine that ranks documents by how closely their text matches a query. It uses TF-IDF vectors and cosine similarity to create a small, understandable information-retrieval system.

## Problem statement

Searching a document collection requires more than checking whether a word appears. A useful search system should give higher priority to terms that are important in a document and uncommon across the collection.

## Objectives

- Learn text tokenization and feature extraction.
- Implement TF-IDF weighting from scratch.
- Rank documents with cosine similarity.
- Build a reusable search engine and CLI.

## Domain and difficulty

- **Domain:** Natural language processing and information retrieval
- **Difficulty:** Beginner to intermediate
- **Learning focus:** Tokenization, TF-IDF, sparse vectors, cosine similarity, ranking, CSV input, and testing

## Features

- Loads document IDs and text from CSV.
- Normalizes text into lowercase tokens.
- Builds document TF-IDF vectors.
- Converts a query into the same vector space.
- Ranks results by cosine similarity.
- Uses deterministic alphabetical tie-breaking.
- Includes five unit tests and sample documents.

## Technology stack

- Python 3.10 or newer
- Python standard library only
- `unittest`

## Algorithm and mathematical intuition

Term frequency measures how often a term appears in one document:

```text
TF(term, document) = term_count / document_length
```

Inverse document frequency gives more weight to terms that appear in fewer documents:

```text
IDF(term) = log((1 + document_count) / (1 + document_frequency)) + 1
```

The feature weight is `TF × IDF`. The query and each document become sparse vectors. Cosine similarity compares their directions:

```text
cosine(A, B) = (A · B) / (||A|| × ||B||)
```

A score closer to `1` means the query and document use similar weighted terms. The project uses smoothed IDF so common words still have a defined value and unseen query terms do not cause an error.

## Project structure

```text
.
├── data/
│   └── documents.csv
├── document_search/
│   ├── __init__.py
│   ├── cli.py
│   └── engine.py
├── tests/
│   └── test_engine.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/Fazilrahman4518-fz/tfidf-document-search.git
cd tfidf-document-search
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
```

No third-party packages are required.

## Run the search engine

```bash
python -m document_search.cli "image pixels" --data data/documents.csv --limit 3
```

Example output:

```text
Query: image pixels
1. computer-vision (score=0.463)
2. data-cleaning (score=0.000)
3. ml-intro (score=0.000)
```

The input CSV must contain `document_id` and `text` columns.

## Test the project

```bash
python -m unittest discover -s tests -v
```

## Limitations

- The engine does not understand synonyms, spelling errors, or word order.
- It has no stemming, lemmatization, or stop-word list.
- The small sample collection is not representative of web-scale search.
- There is no index persistence, web API, or pagination.
- Scores measure text similarity rather than document quality.

## Future improvements

- Add stemming, lemmatization, and configurable stop words.
- Persist the index for faster repeated queries.
- Add phrase matching and field weighting.
- Add precision@k and recall@k evaluation with labeled queries.
- Expose the search engine through a web API.

## License

This project is provided for educational use. The sample documents are original summaries.
