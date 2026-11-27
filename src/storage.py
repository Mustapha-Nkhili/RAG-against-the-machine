import json
from pathlib import Path

from pydantic import ValidationError

from .models import (
    Chunk,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)


class StorageError(Exception):
    pass


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump([c.model_dump() for c in chunks], file)

    except OSError as e:
        raise StorageError(f"cannot write {path}: {e}")


def load_chunks(path: Path) -> list[Chunk]:
    try:
        with path.open(encoding="utf-8") as file:
            data = json.load(file)
    except OSError as e:
        raise StorageError(f"cannot read {path}: {e}")
    except json.JSONDecodeError as e:
        raise StorageError(f"{path} is not valid JSON: {e}")

    if not isinstance(data, list):
        raise StorageError(f"{path} must contain a list of chunks")
    try:
        return [Chunk.model_validate(item) for item in data]
    except ValidationError as e:
        raise StorageError(f"{path} has invalid chunks: {e}")


def save_search_results(search_result: StudentSearchResults, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(search_result.model_dump(), file, indent=2)

    except OSError as e:
        raise StorageError(f"cannot write {path}: {e}")


def load_dataset(path: Path) -> RagDataset:
    try:
        with path.open(encoding="utf-8") as file:
            data = json.load(file)
    except OSError as e:
        raise StorageError(f"cannot read {path}: {e}") from e
    except json.JSONDecodeError as e:
        raise StorageError(f"{path} is not valid JSON: {e}") from e

    try:
        return RagDataset.model_validate(data)
    except ValidationError as e:
        raise StorageError(f"{path} is not a valid dataset: {e}") from e


def save_answers(result: StudentSearchResultsAndAnswer, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(result.model_dump(), file, indent=2)

    except OSError as e:
        raise StorageError(f"cannot write {path}: {e}")


def load_search_results(path: Path) -> StudentSearchResults:
    try:
        with path.open(encoding="utf-8") as file:
            data = json.load(file)
    except OSError as e:
        raise StorageError(f"cannot read {path}: {e}")
    except json.JSONDecodeError as e:
        raise StorageError(f"{path} is not valid JSON: {e}")

    try:
        return StudentSearchResults.model_validate(data)
    except ValidationError as e:
        raise StorageError(f"{path} is not a valid search result: {e}")
