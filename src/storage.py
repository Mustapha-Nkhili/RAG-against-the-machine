import json
from pathlib import Path

from pydantic import ValidationError

from .errors import StorageError
from .models import (
    Chunk,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    """Serialize a list of `Chunk` objects to a JSON file.

    Creates parent directories automatically if they do not exist.

    Args:
        chunks: Chunks to write to disk.
        path: Destination JSON file path.

    Raises:
        StorageError: If creating directories or writing the file fails.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump([c.model_dump() for c in chunks], file)

    except OSError as e:
        raise StorageError(f"cannot write {path}: {e}")


def load_chunks(path: Path) -> list[Chunk]:
    """Read and validate a list of `Chunk` objects from a JSON file.

    Args:
        path: Path to the JSON file containing serialized chunks.

    Returns:
        A list of validated `Chunk` instances.

    Raises:
        StorageError: If the file cannot be read, contains invalid JSON, is
            not a JSON list, or fails Pydantic validation.
    """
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
    """Write a `StudentSearchResults` object to a formatted JSON file.

    Creates parent directories automatically if they do not exist.

    Args:
        search_result: Retrieval results to save.
        path: Destination JSON file path.

    Raises:
        StorageError: If creating directories or writing the file fails.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(search_result.model_dump(), file, indent=2)

    except OSError as e:
        raise StorageError(f"cannot write {path}: {e}")


def load_dataset(path: Path) -> RagDataset:
    """Load and validate a `RagDataset` from a JSON file.

    Args:
        path: Path to the dataset JSON file.

    Returns:
        A validated `RagDataset` instance.

    Raises:
        StorageError: If reading the file, parsing JSON, or validating the
            dataset schema fails.
    """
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
    """Write a `StudentSearchResultsAndAnswer` object to a formatted JSON file.

    Creates parent directories automatically if they do not exist.

    Args:
        result: Retrieval and generated answer results to save.
        path: Destination JSON file path.

    Raises:
        StorageError: If creating directories or writing the file fails.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(result.model_dump(), file, indent=2)

    except OSError as e:
        raise StorageError(f"cannot write {path}: {e}")


def load_search_results(path: Path) -> StudentSearchResults:
    """Load and validate a `StudentSearchResults` object from a JSON file.

    Args:
        path: Path to the saved search results JSON file.

    Returns:
        A validated `StudentSearchResults` instance.

    Raises:
        StorageError: If reading the file, parsing JSON, or validating the
            search results schema fails.
    """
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
