"""A small dependency-free TF-IDF document search engine."""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

_WORDS = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Document:
    document_id: str
    text: str


@dataclass(frozen=True)
class SearchResult:
    document_id: str
    score: float


def load_documents(path: str | Path) -> list[Document]:
    with Path(path).open(newline="", encoding="utf-8") as file:
        rows = csv.DictReader(file)
        if not {"document_id", "text"}.issubset(rows.fieldnames or set()):
            raise ValueError("CSV must contain document_id and text columns")
        documents = [Document(row["document_id"], row["text"]) for row in rows]
    if not documents:
        raise ValueError("The document collection is empty")
    return documents


def tokenize(text: str) -> list[str]:
    return _WORDS.findall(text.lower())


def cosine(left: dict[str, float], right: dict[str, float]) -> float:
    dot = sum(value * right.get(term, 0.0) for term, value in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


class SearchEngine:
    def __init__(self, documents: list[Document]):
        if not documents:
            raise ValueError("At least one document is required")
        self.documents = documents
        tokenized = [tokenize(document.text) for document in documents]
        frequencies: dict[str, int] = {}
        for tokens in tokenized:
            for term in set(tokens):
                frequencies[term] = frequencies.get(term, 0) + 1
        count = len(documents)
        self.vectors = [self._vector(tokens, frequencies, count) for tokens in tokenized]

    @staticmethod
    def _vector(tokens: list[str], frequencies: dict[str, int], count: int) -> dict[str, float]:
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        length = len(tokens) or 1
        return {term: (value / length) * (math.log((1 + count) / (1 + frequencies[term])) + 1) for term, value in counts.items()}

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if limit < 1:
            raise ValueError("limit must be positive")
        frequencies: dict[str, int] = {}
        for document in self.documents:
            for term in set(tokenize(document.text)):
                frequencies[term] = frequencies.get(term, 0) + 1
        query_vector = self._vector(tokenize(query), frequencies, len(self.documents))
        results = [SearchResult(document.document_id, cosine(query_vector, vector)) for document, vector in zip(self.documents, self.vectors)]
        return sorted(results, key=lambda result: (-result.score, result.document_id))[:limit]
