"""A small local vector store: TF-IDF vectors and cosine similarity, held in memory.

It matches words, not meaning. That is enough for a handful of documents and keeps the project
offline. Swap this class for real embeddings if the knowledge base grows.
"""

import math
import re
from collections import Counter
from pathlib import Path

from pydantic import BaseModel

_COMMON = (
    "a an and any are as at be by can do does for from get have how i if in is it me my of on or "
    "our so that the then there this to up us was we what when will with you your"
)
STOPWORDS = frozenset(_COMMON.split())


class Hit(BaseModel):
    id: str
    text: str
    score: float


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(word) for word in words if word not in STOPWORDS]


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


class VectorStore:
    def __init__(self, documents: dict[str, str]) -> None:
        self._documents = documents
        counts = {doc_id: Counter(tokenize(text)) for doc_id, text in documents.items()}
        frequency = Counter(term for terms in counts.values() for term in terms)
        self._idf = {t: math.log((1 + len(documents)) / (1 + n)) + 1 for t, n in frequency.items()}
        self._vectors = {doc_id: self._vector(terms) for doc_id, terms in counts.items()}

    def _vector(self, terms: Counter[str]) -> dict[str, float]:
        weights = {t: n * self._idf[t] for t, n in terms.items() if t in self._idf}
        norm = math.sqrt(sum(w * w for w in weights.values()))
        return {t: w / norm for t, w in weights.items()} if norm else {}

    def search(self, query: str, limit: int = 3) -> list[Hit]:
        vector = self._vector(Counter(tokenize(query)))
        hits = []
        for doc_id, document in self._vectors.items():
            score = sum(weight * document.get(term, 0.0) for term, weight in vector.items())
            if score > 0:
                hits.append(Hit(id=doc_id, text=self._documents[doc_id], score=round(score, 2)))
        return sorted(hits, key=lambda hit: (-hit.score, hit.id))[:limit]


def load_markdown(directory: Path) -> dict[str, str]:
    """Split each markdown file into one passage per `##` section, id `file#section`."""
    passages: dict[str, str] = {}
    for path in sorted(directory.glob("*.md")):
        for section in path.read_text(encoding="utf-8").split("\n## ")[1:]:
            title, _, body = section.partition("\n")
            slug = "-".join(re.findall(r"[a-z0-9]+", title.lower()))
            passages[f"{path.stem}#{slug}"] = f"{title.strip()}\n{body.strip()}"
    if not passages:
        raise FileNotFoundError(f"No markdown passages found in {directory}")
    return passages
