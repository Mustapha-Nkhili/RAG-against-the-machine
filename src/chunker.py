from itertools import pairwise

from .models import Chunk


class ChunkerError(Exception):
    pass


class Chunker:
    def character_text_splitter(
        self, file_path: str, max_chunk_size: int
    ) -> list[Chunk]:
        if max_chunk_size < 1:
            raise ChunkerError("max_chunk_size must be at least 1")

        try:
            with open(file_path, "r", encoding="utf-8") as file:
                data = file.read()
        except OSError as e:
            raise ChunkerError(e)

        chunks: list[Chunk] = []
        for start in range(0, len(data), max_chunk_size):
            last = min(start + max_chunk_size, len(data)) - 1
            chunks.append(
                Chunk(
                    file_path=file_path,
                    first_character_index=start,
                    last_character_index=last,
                    text=data[start : last + 1],
                )
            )

        return chunks

    def find_markdown_cut_points(self, text: str) -> list[int]:
        positions = []
        position = 0
        is_in_block = False
        valid_headers = ("# ", "## ", "### ", "#### ", "##### ", "###### ")

        for line in text.split("\n"):
            if line.lstrip().startswith("```"):
                is_in_block = not is_in_block

            if not is_in_block and line.lstrip().startswith(valid_headers):
                positions.append(position)

            position += len(line) + 1

        return positions

    def get_ranges(self, text: str, cut_points: list[int]) -> list[tuple[int, int]]:
        valid_points = {point for point in cut_points if 0 < point < len(text)}
        boundaries = sorted(valid_points | {0, len(text)})

        return list(pairwise(boundaries))

    def split_range(
        self, text: str, start: int, end: int, max_size: int
    ) -> list[tuple[int, int]]:
        chunks = []

        while end - start > max_size:
            window_end = start + max_size
            min_cut = start + max_size // 2
            cut = window_end

            for pattern in ("\n\n", "\n"):
                found = text.rfind(pattern, start, window_end)
                if found != -1 and found + len(pattern) > min_cut:
                    cut = found + len(pattern)
                    break

            chunks.append((start, cut))
            start = cut

        chunks.append((start, end))
        return chunks

    def chunk_markdown(
        self, text: str, max_chunk_size: int, file_path: str
    ) -> list[Chunk]:
        if max_chunk_size < 1:
            raise ChunkerError("max_chunk_size must be at least 1")

        cut_points = self.find_markdown_cut_points(text)
        ranges = self.get_ranges(text, cut_points)

        splited_ranges = []
        for start, end in ranges:
            splited_range = self.split_range(text, start, end, max_chunk_size)
            splited_ranges += splited_range

        chunks = []
        for start, end in splited_ranges:
            if not text[start:end].strip():
                continue

            chunks.append(
                Chunk(
                    file_path=file_path,
                    first_character_index=start,
                    last_character_index=end - 1,
                    text=text[start:end],
                )
            )

        return chunks
