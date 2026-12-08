from pathlib import Path
from data_models import MinimalSource, ContextSource


class ContextBuilder:
    """Build the context from retrieved source locations."""
    def _read_source(self, source: MinimalSource) -> ContextSource | None:
        """Extract the original content of a retrieved source."""
        try:
            path: Path = Path(source.file_path)
            content: str = path.read_text(encoding="utf-8")

            start: int = source.first_character_index
            end: int = source.last_character_index

            if not 0 <= start < end <= len(content):
                return None

            if end - start > 2000:
                return None

            return ContextSource(
                file_path=source.file_path,
                first_character_index=start,
                last_character_index=end,
                content=content[start:end]
            )

        except (OSError, UnicodeError):
            return None

    def build(self, sources: list[MinimalSource]) -> list[ContextSource]:
        """Build a list of valid context sources."""
        context: list[ContextSource] = []

        for source in sources:
            result = self._read_source(source)

            if result is not None:
                context.append(result)

        return context
