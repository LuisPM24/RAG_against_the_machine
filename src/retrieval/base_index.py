from abc import ABC, abstractmethod
from indexing import Chunk


class BaseIndex(ABC):
    """Define the common interface for retrieval indexes."""

    @abstractmethod
    def build(self, chunks: list[list[Chunk]]) -> None:
        """Build the index from chunks."""
        pass

    @abstractmethod
    def search(self, query: str, k: int) -> list[Chunk]:
        """Return the top-k most relevant chunks."""
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """Save the index to disk."""
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """Load a previously saved index."""
        pass
