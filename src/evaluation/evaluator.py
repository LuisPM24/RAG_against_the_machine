from data_models import (MinimalSource, AnsweredQuestion,
                         RagDataset, StudentSearchResults)


class Evaluator:
    """Evaluate the retrieval quality of a RAG system."""
    def __init__(self, iou_threshold: float = 0.05) -> None:
        """Initialize the evaluator with an IoU threshold."""
        if not 0 < iou_threshold <= 1:
            raise ValueError("Invalid IoU threshold")
        self.iou_threshold: float = iou_threshold

    def _calculate_iou(self, expected: MinimalSource,
                       retrieved: MinimalSource) -> float:
        """Calculate the IoU between two character ranges."""
        intersection: int = max(0, min(expected.last_character_index,
                                       retrieved.last_character_index) - max(
                                           expected.first_character_index,
                                           retrieved.first_character_index))

        expected_length: int = (expected.last_character_index
                                - expected.first_character_index)
        retrieved_length: int = (retrieved.last_character_index
                                 - retrieved.first_character_index)
        union: int = (expected_length + retrieved_length - intersection)

        if union <= 0:
            return 0.0

        return intersection / union

    def _is_match(self, expected: MinimalSource,
                  retrieved: MinimalSource) -> bool:
        """Check whether a retrieved source matches a reference."""
        if expected.file_path != retrieved.file_path:
            return False
        return (self._calculate_iou(expected, retrieved) >= self.iou_threshold)

    def recall_at_k(self, expected: list[MinimalSource],
                    retrieved: list[MinimalSource], k: int) -> float:
        """Calculate the recall at k for a single question."""
        if not expected or k <= 0:
            return 0.0

        top_k: list[MinimalSource] = retrieved[:k]
        matches: int = 0

        for source in expected:
            if any(self._is_match(source, result) for result in top_k):
                matches += 1

        return matches / len(expected)

    def evaluate(self, results: StudentSearchResults, dataset: RagDataset,
                 k: int) -> float:
        """Calculate the mean recall at k across the dataset."""
        retrieved_by_id: dict[str, list[MinimalSource]] = {
            result.question_id: result.retrieved_sources
            for result in results.search_results
        }

        recalls: list[float] = []

        for question in dataset.rag_questions:
            if not isinstance(question, AnsweredQuestion):
                continue

            if not question.sources:
                continue

            retrieved: list[MinimalSource] = (
                retrieved_by_id.get(question.question_id, [])
            )
            recall: float = self.recall_at_k(question.sources, retrieved, k)
            recalls.append(recall)

        if not recalls:
            raise ValueError("No valid answered questions found")

        return sum(recalls) / len(recalls)
