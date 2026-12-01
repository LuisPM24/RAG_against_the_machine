from pathlib import Path
from time import perf_counter
from uuid import uuid4
from tqdm import tqdm
from indexing import Indexer
from retrieval import TFIDFIndex
from data_models import (MinimalSource,
                         MinimalSearchResults,
                         StudentSearchResults,
                         RagDataset)


class CLI:
    """Provide the command-line interface for the RAG system."""

    def index(self, max_chunk_size: int = 2000,
              corpus_path: str = "data/raw",
              index_path: str = "data/processed/tfidf_index.json"
              ) -> None:
        """Build and persist the TF-IDF index."""
        start: float = perf_counter()

        indexer = Indexer(
            max_chunk_size=max_chunk_size,
            corpus_path=Path(corpus_path)
        )

        documents = indexer.chunking()

        if not documents:
            raise ValueError("No valid documents were found")

        retriever = TFIDFIndex()
        retriever.build(documents)
        retriever.save(index_path)

        print("Indexing completed successfully")
        print(f"Index saved to: {index_path}")
        print(f"Documents: {len(documents)}")
        print(f"Chunks: {sum(len(doc) for doc in documents)}")
        print(f"Total time: {perf_counter() - start:.3f} s")

    def _retrieve(self, retriever: TFIDFIndex,
                  question_id: str, question: str, k: int
                  ) -> MinimalSearchResults:
        """Retrieve and format the relevant sources for a question."""
        chunks = retriever.search(question, k)
        sources: list[MinimalSource] = []

        for chunk in chunks:
            sources.append(
                MinimalSource(
                    file_path=chunk.file_path.as_posix(),
                    first_character_index=chunk.first_character_index,
                    last_character_index=chunk.last_character_index
                )
            )

        return MinimalSearchResults(
            question_id=question_id,
            question=question,
            retrieved_sources=sources
        )

    def _save_results(self, results: StudentSearchResults,
                      path: Path) -> None:
        """Save search results to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            file.write(results.model_dump_json(indent=4))

    def search(self, query: str, k: int = 5,
               index_path: str = "data/processed/tfidf_index.json",
               output_path: str = "data/output/search_results/query.json"
               ) -> None:
        """Retrieve the top-k most relevant sources."""
        if k < 0:
            raise ValueError("k cannot be negative")

        retriever = TFIDFIndex()
        retriever.load(index_path)

        result = self._retrieve(retriever, str(uuid4()), query, k)
        output = StudentSearchResults(search_results=[result], k=k)
        path = Path(output_path)

        self._save_results(output, path)

        print(output.model_dump_json(indent=4))
        print(f"\nResults saved to: {path}")

    def search_dataset(self, dataset_path: str, k: int = 5,
                       save_directory: str = "data/output/search_results",
                       index_path: str = "data/processed/tfidf_index.json"
                       ) -> None:
        """Retrieve relevant sources for every question in a dataset."""
        if k < 0:
            raise ValueError("k cannot be negative")

        start: float = perf_counter()
        path = Path(dataset_path)

        with path.open("r", encoding="utf-8") as file:
            dataset = RagDataset.model_validate_json(file.read())

        retriever = TFIDFIndex()
        retriever.load(index_path)
        results: list[MinimalSearchResults] = []

        for question in tqdm(dataset.rag_questions,
                             desc="Retrieving sources",
                             unit="question"):
            result = self._retrieve(retriever, question.question_id,
                                    question.question, k)
            results.append(result)

        output = StudentSearchResults(search_results=results, k=k)
        output_path = Path(save_directory) / path.name
        self._save_results(output, output_path)
        elapsed: float = perf_counter() - start

        print("\nDataset retrieval completed successfully")
        print(f"Questions: {len(results)}")
        print(f"Requested sources per question: {k}")
        print(f"Total time: {elapsed:.3f} s")

        if results:
            print(
                f"Average time per question: "
                f"{elapsed / len(results):.3f} s"
            )
        print(f"Results saved to: {output_path}")
