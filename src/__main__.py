import sys
from pathlib import Path

from .chunker import Chunker, ChunkerError


def main():
    try:
        chunker = Chunker()

        dir_path = Path("./data/raw/vllm-0.10.1/docs")
        chunks = []
        for file_path in dir_path.rglob("*.md"):
            file_chunks = chunker.chunk_file(str(file_path), 2000)

            chunks += file_chunks

        chunker.chunk_file(
            "./data/raw/vllm-0.10.1/tests/async_engine/api_server_async_engine.py",
            2000,
        )

    except ChunkerError as e:
        print(f"Chunker Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
