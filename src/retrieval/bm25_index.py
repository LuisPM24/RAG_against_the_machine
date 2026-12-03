import math
from collections import Counter
from heapq import nlargest
from pathlib import Path
from pydantic import BaseModel, model_validator
from tqdm import tqdm
from indexing import Chunk
from .base_index import BaseIndex
from .tokenizer import Tokenizer


class BM25IndexData(BaseModel):
    """Represent the persistent data of a BM25 index."""

    chunks: list[Chunk]
    postings: dict[str, dict[int, int]]
    doc_lengths: list[int]
    idf: dict[str, float]
    avgdl: float
    k1: float
    b: float

    @model_validator(mode="after")
    def validate_structure(self) -> "BM25IndexData":
        """Validate the structure of the BM25 index."""

        if len(self.chunks) != len(self.doc_lengths):
            raise ValueError("Invalid number of document lengths")

        if self.k1 <= 0 or not math.isfinite(self.k1):
            raise ValueError("Invalid k1 parameter")

        if not 0 <= self.b <= 1:
            raise ValueError("Invalid b parameter")

        if any(length < 0 for length in self.doc_lengths):
            raise ValueError("Invalid document length")

        expected_avg: float = (
            sum(self.doc_lengths) / len(self.doc_lengths)
            if self.doc_lengths else 0.0
        )

        if not math.isclose(self.avgdl, expected_avg):
            raise ValueError("Invalid average document length")

        if self.postings.keys() != self.idf.keys():
            raise ValueError("Invalid vocabulary")

        for term, posting in self.postings.items():
            if not math.isfinite(self.idf[term]):
                raise ValueError("Invalid IDF value")
            if self.idf[term] <= 0 or not posting:
                raise ValueError("Invalid term data")

            for chunk_id, frequency in posting.items():
                if not 0 <= chunk_id < len(self.chunks):
                    raise ValueError("Invalid chunk identifier")

                if not 0 < frequency <= self.doc_lengths[chunk_id]:
                    raise ValueError("Invalid term frequency")
        return self


class BM25Index(BaseIndex):
    """Implement lexical retrieval using BM25."""
    def __init__(self, k1: float = 1.5,
                 b: float = 0.75) -> None:
        """Initialize the BM25 index."""

        if k1 <= 0 or not math.isfinite(k1):
            raise ValueError("k1 must be positive and finite")

        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        self.tokenizer: Tokenizer = Tokenizer()
        self.k1: float = k1
        self.b: float = b
        self.chunks: list[Chunk] = []
        self.postings: dict[str, dict[int, int]] = {}
        self.doc_lengths: list[int] = []
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0

    def build(self, chunks: list[list[Chunk]]) -> None:
        """Build the BM25 index from documents."""
        self.chunks = [chunk for document in chunks for chunk in document]
        self.postings = {}
        self.doc_lengths = []
        self.idf = {}
        self.avgdl = 0.0

        if not self.chunks:
            return

        for chunk_id, chunk in enumerate(tqdm(self.chunks,
                                              desc="Building BM25 index",
                                              unit="chunk")):

            tokens: list[str] = self.tokenizer.tokenize(chunk.content)
            frequencies: Counter[str] = Counter(tokens)
            self.doc_lengths.append(len(tokens))

            for term, frequency in frequencies.items():
                if term not in self.postings:
                    self.postings[term] = {}
                self.postings[term][chunk_id] = frequency

        total_chunks: int = len(self.chunks)
        self.avgdl = sum(self.doc_lengths) / total_chunks

        for term, posting in self.postings.items():
            df: int = len(posting)

            self.idf[term] = math.log1p((total_chunks - df + 0.5) / (df + 0.5))

    def _score_term(self, term: str, chunk_id: int,
                    frequency: int) -> float:
        """Calculate the BM25 contribution of a single term."""

        length: int = self.doc_lengths[chunk_id]
        numerator: float = frequency * (self.k1 + 1)
        normalization: float = self.k1 * (
            1 - self.b + self.b * length / self.avgdl
        )
        denominator: float = frequency + normalization
        return self.idf[term] * numerator / denominator

    def search(self, query: str, k: int) -> list[Chunk]:
        """Return the k most relevant chunks for a query."""
        if not query.strip() or k <= 0 or not self.chunks:
            return []

        if self.avgdl <= 0:
            return []

        terms: set[str] = set(self.tokenizer.tokenize(query))
        scores: dict[int, float] = {}

        for term in sorted(terms):
            posting: dict[int, int] = self.postings.get(term, {})
            for chunk_id, frequency in posting.items():
                score: float = self._score_term(term, chunk_id, frequency)
                scores[chunk_id] = (scores.get(chunk_id, 0.0) + score)

        ranked: list[int] = nlargest(k, scores,
                                     key=lambda chunk_id: (
                                         scores[chunk_id], -chunk_id
                                         ))
        return [self.chunks[chunk_id] for chunk_id in ranked]

    def save(self, path: str) -> None:
        """Save the BM25 index to a JSON file."""
        index_path: Path = Path(path)
        index_path.parent.mkdir(parents=True, exist_ok=True)

        data = BM25IndexData(chunks=self.chunks, postings=self.postings,
                             doc_lengths=self.doc_lengths, idf=self.idf,
                             avgdl=self.avgdl, k1=self.k1, b=self.b)

        with index_path.open("w", encoding="utf-8") as file:
            file.write(data.model_dump_json())

    def load(self, path: str) -> None:
        """Load and validate a previously saved BM25 index."""

        index_path: Path = Path(path)

        with index_path.open("r", encoding="utf-8") as file:
            data = BM25IndexData.model_validate_json(file.read())

        self.chunks = data.chunks
        self.postings = data.postings
        self.doc_lengths = data.doc_lengths
        self.idf = data.idf
        self.avgdl = data.avgdl
        self.k1 = data.k1
        self.b = data.b
