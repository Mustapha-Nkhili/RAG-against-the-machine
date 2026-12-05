from pathlib import Path

import bm25s

from .errors import RetrieverError
from .models import MinimalSource
from .storage import load_chunks
from .tokenizer import tokenize


class Retriever:
    """Retrieves relevant source spans from a saved BM25 index."""

    def __init__(self, index_dir: Path | None = None) -> None:
        """Load the BM25 index and serialized chunks from disk.

        Args:
            index_dir: Directory containing the `bm25` index folder and
                `chunks.json`. Defaults to `Path("data/processed")`.

        Raises:
            RetrieverError: If the BM25 index is missing, corrupted, fails
                to load or chunks json file is out of sync.
            StorageError: If `chunks.json` cannot be loaded or validated.
        """

        if index_dir is None:
            index_dir = Path("data/processed")
        try:
            self.bm25 = bm25s.BM25.load(str(index_dir / "bm25"))
        except FileNotFoundError:
            raise RetrieverError(
                f"no index found in {index_dir} run 'index' first"
            )
        except OSError as e:
            raise RetrieverError(f"index in {index_dir} is corrupted: {e}")
        except Exception as e:
            raise RetrieverError(f"An unexpected error occured: {e}")
        self.chunks = load_chunks(index_dir / "chunks.json")

        if self.bm25.scores["num_docs"] != len(self.chunks):
            raise RetrieverError(
                f"chunks.json in {index_dir} is out of sync, "
                "run 'index' command again"
            )

    def search(self, query: str, k: int = 10) -> list[MinimalSource]:
        """Search the index and return up to `k` matching source spans.

        Tokenizes the query, scores indexed chunks using BM25, and filters out
        results with a score of zero or lower.

        Args:
            query: Search query string.
            k: Maximum number of top results to return.

        Returns:
            A ranked list of `MinimalSource` spans with positive BM25 scores,
            or an empty list if `k <= 0` or `query` produces no tokens.
        """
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
