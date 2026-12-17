from __future__ import annotations

import argparse
from pathlib import Path

from .engine import SearchEngine, load_documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Search a document collection with TF-IDF")
    parser.add_argument("query")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "documents.csv")
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    results = SearchEngine(load_documents(args.data)).search(args.query, args.limit)
    print(f"Query: {args.query}")
    for rank, result in enumerate(results, start=1):
        print(f"{rank}. {result.document_id} (score={result.score:.3f})")


if __name__ == "__main__":
    main()
