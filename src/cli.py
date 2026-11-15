from pathlib import Path

import bm25s
from tqdm import tqdm

from .chunker import SUPPORTED_EXTENSIONS, Chunker, ChunkerError
from .storage import save_chunks
from .tokenizer import tokenize


class IndexerError(Exception):
    pass


class CLI:
    def index(self, max_chunk_size: int = 2000) -> None:
        chunker = Chunker()
        raw_dir = Path("data/raw")
        if not raw_dir.is_dir():
            raise IndexerError(f"folder not found: {raw_dir}")

        files = sorted(
            f
            for f in raw_dir.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            raise IndexerError(f"no supported file found under {raw_dir}")

        chunks = []

        for file in tqdm(files, desc="Chunking", unit="file"):
            try:
                file_chunks = chunker.chunk_file(str(file), max_chunk_size)
                chunks.extend(file_chunks)
            except ChunkerError:
                tqdm.write(f"{file} has an error SKIPPED")
                continue

        if not chunks:
            raise IndexerError("no valid chunks exist on data")

        data_tokens = [
            tokenize(c.text) for c in tqdm(chunks, desc="tokenizing", unit="chunk")
        ]
        with tqdm(total=3, desc="Building index", unit="step") as bar:
            bar.set_postfix_str("BM25 indexing")
            retriever = bm25s.BM25()
            retriever.index(data_tokens, show_progress=False)
            bar.update()

            bar.set_postfix_str("saving BM25")
            retriever.save("data/processed/bm25")
            bar.update()

            bar.set_postfix_str("saving chunks")
            save_chunks(chunks, Path("data/processed/chunks.json"))
            bar.update()

        print("Ingestion complete! Indices saved under data/processed/")
