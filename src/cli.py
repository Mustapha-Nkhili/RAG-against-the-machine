from pathlib import Path

import bm25s

from .chunker import SUPPORTED_EXTENSIONS, Chunker, ChunkerError
from .storage import save_chunks
from .tokenizer import tokenize


class CLI:
    def index(self, max_chunk_size: int = 2000) -> None:
        chunker = Chunker()
        raw_dir = Path("data/raw")
        files = [
            f
            for f in raw_dir.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        chunks = []

        for file in files:
            try:
                file_chunks = chunker.chunk_file(str(file), max_chunk_size)
                chunks.extend(file_chunks)
            except ChunkerError:
                print(f"{file} has an error SKIPPED")
                continue

        data_tokens = [tokenize(c.text) for c in chunks]
        retriever = bm25s.BM25()
        retriever.index(data_tokens)
        retriever.save("data/processed/bm25")
        save_chunks(chunks, Path("data/processed/chunks.json"))
