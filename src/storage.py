import json
from pathlib import Path

from .models import Chunk


class StorageError(Exception):
    pass


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump([c.model_dump() for c in chunks], file)

    except OSError as e:
        raise StorageError(f"cannot write {path}: {e}")
