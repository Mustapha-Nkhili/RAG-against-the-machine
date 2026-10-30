from .models import MinimalSource


class ChunkerError(Exception):
    pass

class Chunker:
    def character_text_splitter(self, file_path: str, max_chunk_size: int) -> list[MinimalSource]:
        if max_chunk_size < 1:
            raise ChunkerError("max_chunk_size must be at least 1")

        try:
            with open(file_path, "r", encoding="utf-8") as file:
                data = file.read()
        except OSError as e:
            raise ChunkerError(e)

        chunks: list[MinimalSource] = []
        for start in range(0, len(data), max_chunk_size):
            last = min(start + max_chunk_size, len(data)) - 1
            chunks.append(
                MinimalSource(
                    file_path=file_path,
                    first_character_index=start,
                    last_character_index=last,
                )
            )

        return chunks
