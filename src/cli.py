from pathlib import Path
from time import perf_counter
from uuid import uuid4
from tqdm import tqdm
from indexing import Indexer
from retrieval import BaseIndex, TFIDFIndex, BM25Index
from evaluation import Evaluator
from data_models import (MinimalSource, MinimalSearchResults,
                         StudentSearchResults, RagDataset,
                         MinimalAnswer, StudentSearchResultsAndAnswer)


class CLI:
    """Provide the command-line interface for the RAG system."""

    def _create_retriever(self, method: str, k1: float = 1.5, b: float = 0.75
                          ) -> BaseIndex:
        """Create the selected retrieval index."""
        method = method.lower().strip()
        if method == "tfidf":
            return TFIDFIndex()
        elif method == "bm25":
            return BM25Index(k1=k1, b=b)
        raise ValueError(f"Unknown retrieval method: {method}")

    def _get_index_path(self, method: str, index_path: str | None = None
                        ) -> str:
        """Return the path of the selected retrieval index."""
        if index_path is not None:
            return index_path
        return f"data/processed/{method.lower().strip()}_index.json"

    def index(self, max_chunk_size: int = 2000, corpus_path: str = "data/raw",
              index_path: str | None = None, method: str = "tfidf",
              k1: float = 1.5, b: float = 0.75) -> None:
        """Build and persist the selected retrieval index."""
        start: float = perf_counter()
        method = method.lower().strip()
        retriever = self._create_retriever(method, k1, b)
        index_path = self._get_index_path(method, index_path)

        indexer = Indexer(
            max_chunk_size=max_chunk_size,
            corpus_path=Path(corpus_path)
        )

        documents = indexer.chunking()

        if not documents:
            raise ValueError("No valid documents were found")

        retriever.build(documents)
        retriever.save(index_path)

        print("Indexing completed successfully")
        print(f"Index saved to: {index_path}")
        print(f"Documents: {len(documents)}")
        print(f"Chunks: {sum(len(doc) for doc in documents)}")
        print(f"Total time: {perf_counter() - start:.3f} s")

    def _retrieve(self, retriever: BaseIndex, question_id: str, question: str,
                  k: int) -> MinimalSearchResults:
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

    def _save_results(
        self,
        results: StudentSearchResults | StudentSearchResultsAndAnswer,
        path: Path
    ) -> None:
        """Save search or generation results to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            file.write(results.model_dump_json(indent=4))

    def search(self, query: str, k: int = 5, index_path: str | None = None,
               output_path: str = "data/output/search_results/query.json",
               method: str = "tfidf") -> None:
        """Retrieve the top-k most relevant sources."""
        if k < 0:
            raise ValueError("k cannot be negative")

        retriever = self._create_retriever(method)
        index_path = self._get_index_path(method, index_path)
        retriever.load(index_path)

        result = self._retrieve(retriever, str(uuid4()), query, k)
        output = StudentSearchResults(search_results=[result], k=k)
        path = Path(output_path)

        self._save_results(output, path)
        print(output.model_dump_json(indent=4))

    def search_dataset(self, dataset_path: str, k: int = 5,
                       save_directory: str = "data/output/search_results",
                       index_path: str | None = None, method: str = "tfidf"
                       ) -> None:
        """Retrieve relevant sources for every question in a dataset."""
        if k < 0:
            raise ValueError("k cannot be negative")

        start: float = perf_counter()
        path = Path(dataset_path)

        with path.open("r", encoding="utf-8") as file:
            dataset = RagDataset.model_validate_json(file.read())

        retriever = self._create_retriever(method)
        index_path = self._get_index_path(method, index_path)
        retriever.load(index_path)
        results: list[MinimalSearchResults] = []

        for question in tqdm(dataset.rag_questions, desc="Retrieving sources",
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

    def evaluate(self, student_search_results_path: str, dataset_path: str
                 ) -> None:
        """Evaluate retrieval results against a reference dataset."""
        results_path: Path = Path(student_search_results_path)
        reference_path: Path = Path(dataset_path)

        with results_path.open("r", encoding="utf-8") as file:
            results = StudentSearchResults.model_validate_json(file.read())

        with reference_path.open("r", encoding="utf-8") as file:
            dataset = RagDataset.model_validate_json(file.read())

        evaluator = Evaluator()
        k_values: list[int] = [1, 3, 5, 10]

        print("\nEvaluation Results")
        print("=" * 40)

        for k in k_values:
            if k > results.k:
                continue

            recall: float = evaluator.evaluate(results, dataset, k)
            print(f"Recall@{k}: {recall:.3f}")

    def answer(self, query: str, k: int = 5, index_path: str | None = None,
               method: str = "tfidf",
               output_path: str = (
                   "data/output/search_results_and_answer/query.json"
               ),
               model_name: str = "Qwen/Qwen3-0.6B",
               max_tokens: int = 4096,
               max_new_tokens: int = 512
               ) -> None:
        """Retrieve sources and generate an answer."""
        from generation import ContextBuilder, Generator

        if k < 0:
            raise ValueError("k cannot be negative")

        retriever = self._create_retriever(method)
        index_path = self._get_index_path(method, index_path)
        retriever.load(index_path)

        result = self._retrieve(retriever, str(uuid4()),
                                query, k)
        builder = ContextBuilder()
        context = builder.build(result.retrieved_sources)
        answer: str = "Insufficient context to answer the question."
        if query.strip() and context:
            generator = Generator(model_name, max_tokens,
                                  max_new_tokens)
            answer = generator.generate(query, context)

        answered = MinimalAnswer(question_id=result.question_id,
                                 question=result.question,
                                 retrieved_sources=result.retrieved_sources,
                                 answer=answer)

        output = StudentSearchResultsAndAnswer(search_results=[answered],
                                               k=k)

        self._save_results(output, Path(output_path))
        print(output.model_dump_json(indent=4))

    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str = (
                           "data/output/search_results_and_answer"
                       ), model_name: str = "Qwen/Qwen3-0.6B",
                       max_tokens: int = 4096,
                       max_new_tokens: int = 512
                       ) -> None:
        """Generate answers for a dataset of search results."""
        from generation import ContextBuilder, Generator

        start: float = perf_counter()
        path: Path = Path(student_search_results_path)

        with path.open("r", encoding="utf-8") as file:
            dataset = StudentSearchResults.model_validate_json(
                file.read()
            )

        builder = ContextBuilder()
        generator: Generator | None = None
        results: list[MinimalAnswer] = []

        for result in tqdm(dataset.search_results,
                           desc="Generating answers",
                           unit="question"):
            context = builder.build(result.retrieved_sources)
            answer: str = ("Insufficient context to answer the question.")

            if result.question.strip() and context:
                if generator is None:
                    generator = Generator(model_name, max_tokens,
                                          max_new_tokens)

                answer = generator.generate(result.question, context)

            results.append(
                MinimalAnswer(question_id=result.question_id,
                              question=result.question,
                              retrieved_sources=result.retrieved_sources,
                              answer=answer))

        output = StudentSearchResultsAndAnswer(search_results=results,
                                               k=dataset.k)
        output_path: Path = Path(save_directory) / path.name
        self._save_results(output, output_path)

        print("\nDataset generation completed successfully")
        print(f"Questions: {len(results)}")
        print(f"Total time: {perf_counter() - start:.3f} s")
        print(f"Results saved to: {output_path}")
