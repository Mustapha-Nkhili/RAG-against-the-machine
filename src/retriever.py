from pathlib import Path

import bm25s

from .errors import RetrieverError
from .models import MinimalSource
from .storage import load_chunks
from .tokenizer import tokenize


class Retriever:
    def __init__(self, index_dir: Path | None = None) -> None:
        if index_dir is None:
            index_dir = Path("data/processed")
        try:
            self.bm25 = bm25s.BM25.load(str(index_dir / "bm25"))
        except FileNotFoundError:
            raise RetrieverError(f"no index found in {index_dir} run 'index' first")
        except OSError as e:
            raise RetrieverError(f"index in {index_dir} is corrupted: {e}")
        except Exception as e:
            raise RetrieverError(f"An unexpected error occured: {e}")
        self.chunks = load_chunks(index_dir / "chunks.json")

    def search(self, query: str, k: int = 10) -> list[MinimalSource]:
        tokens = tokenize(query)
        k = min(k, len(self.chunks))
        if k <= 0 or not tokens:
            return []

        ids, scores = self.bm25.retrieve([tokens], k=k, show_progress=False)
        return [
            MinimalSource(
                file_path=self.chunks[i].file_path,
                first_character_index=self.chunks[i].first_character_index,
                last_character_index=self.chunks[i].last_character_index,
            )
            for i, score in zip(ids[0], scores[0])
            if score > 0
        ]
