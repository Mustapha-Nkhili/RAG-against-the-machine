import ast
from itertools import pairwise
from pathlib import Path

from .models import Chunk


class ChunkerError(Exception):
    pass


SUPPORTED_EXTENSIONS = {".py", ".md", ".txt"}


class Chunker:
    def _get_file_raw_content(self, file_path: str) -> str:
        try:
            with open(
                file_path, "r", encoding="utf-8", newline="", errors="replace"
            ) as file:
                text = file.read()
        except OSError as e:
            raise ChunkerError(e)

        return text

    def character_text_splitter(
        self, text: str, file_path: str, max_chunk_size: int
    ) -> list[Chunk]:
        if max_chunk_size < 1:
            raise ChunkerError("max_chunk_size must be at least 1")

        chunks: list[Chunk] = []
        for start in range(0, len(text), max_chunk_size):
            last = min(start + max_chunk_size, len(text)) - 1
            chunks.append(
                Chunk(
                    file_path=file_path,
                    first_character_index=start,
                    last_character_index=last,
                    text=text[start : last + 1],
                )
            )

        return chunks

    def _find_markdown_cut_points(self, text: str) -> list[int]:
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

    def _get_ranges(self, text: str, cut_points: list[int]) -> list[tuple[int, int]]:
        valid_points = {point for point in cut_points if 0 < point < len(text)}
        boundaries = sorted(valid_points | {0, len(text)})

        return list(pairwise(boundaries))

    def _split_range(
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

    def _ranges_to_chunks(
        self, text: str, ranges: list[tuple[int, int]], file_path: str
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        for start, end in ranges:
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

    def _parse_heading(self, line: str) -> tuple[int, str] | None:
        stripped = line.lstrip()
        level = len(stripped) - len(stripped.lstrip("#"))
        if not 1 <= level <= 6 or not stripped[level:].startswith(" "):
            return None
        title = stripped[level:].strip()
        return (level, title) if title else None

    def _find_markdown_headings(self, text: str) -> list[tuple[int, int, str]]:
        headings: list[tuple[int, int, str]] = []
        position = 0
        is_in_block = False

        for line in text.split("\n"):
            if line.lstrip().startswith("```"):
                is_in_block = not is_in_block
            elif not is_in_block:
                parsed = self._parse_heading(line)
                if parsed is not None:
                    headings.append((position, parsed[0], parsed[1]))
            position += len(line) + 1

        return headings

    def _breadcrumb(self, headings: list[tuple[int, int, str]], start: int) -> str:
        stack: list[tuple[int, str]] = []

        for position, level, title in headings:
            if position > start:
                break
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))

        return " > ".join(title for _, title in stack)

    def _chunk_markdown(
        self, text: str, max_chunk_size: int, file_path: str
    ) -> list[Chunk]:
        cut_points = self._find_markdown_cut_points(text)
        ranges = self._get_ranges(text, cut_points)

        splited_ranges = []
        for start, end in ranges:
            splited_range = self._split_range(text, start, end, max_chunk_size)
            splited_ranges += splited_range

        chunks = self._ranges_to_chunks(text, splited_ranges, file_path)

        headings = self._find_markdown_headings(text)
        for chunk in chunks:
            chunk.context = self._breadcrumb(headings, chunk.first_character_index)

        return chunks

    def _find_python_cut_points(self, text: str, max_size: int) -> list[int]:
        line_starts: list[int] = [0]
        for line in text.split("\n"):
            line_starts.append(line_starts[-1] + len(line) + 1)

        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            return []

        return self._collect_cut_points(tree.body, line_starts, max_size)

    def _collect_cut_points(
        self,
        nodes: list[ast.stmt],
        line_starts: list[int],
        max_size: int,
    ) -> list[int]:
        positions: list[int] = []
        stack: list[ast.stmt] = list(nodes)

        while stack:
            node = stack.pop()
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue

            first_line = min(
                [node.lineno] + [dec.lineno for dec in node.decorator_list]
            )
            start = line_starts[first_line - 1]
            positions.append(start)

            if isinstance(node, ast.ClassDef):
                end = line_starts[node.end_lineno or node.lineno]
                if end - start > max_size:
                    stack.extend(node.body)

        return positions

    def _chunk_python(self, text: str, max_chunk_size: int, file_path: str):
        cut_points = self._find_python_cut_points(text, max_chunk_size)
        ranges = self._get_ranges(text, cut_points)

        splited_ranges = []
        for start, end in ranges:
            splited_range = self._split_range(text, start, end, max_chunk_size)
            splited_ranges += splited_range

        return self._ranges_to_chunks(text, splited_ranges, file_path)

    def _chunk_text(
        self, text: str, max_chunk_size: int, file_path: str
    ) -> list[Chunk]:
        ranges = self._split_range(text, 0, len(text), max_chunk_size)
        return self._ranges_to_chunks(text, ranges, file_path)

    def chunk_file(self, file_path: str, max_chunk_size: int) -> list[Chunk]:
        if max_chunk_size < 1:
            raise ChunkerError("max_chunk_size must be at least 1")

        path = Path(file_path)
        if not path.is_file():
            raise ChunkerError(f"{path} is not a file")

        extension = path.suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            return []

        chunks = []
        text = self._get_file_raw_content(file_path)

        if extension == ".md":
            chunks = self._chunk_markdown(text, max_chunk_size, str(path))
        elif extension == ".py":
            chunks = self._chunk_python(text, max_chunk_size, str(path))
        else:
            chunks = self._chunk_text(text, max_chunk_size, str(path))

        return chunks
