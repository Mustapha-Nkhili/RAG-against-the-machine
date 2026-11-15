import sys
import time

import fire

from .chunker import ChunkerError
from .cli import CLI, IndexerError


def main() -> None:
    try:
        fire.Fire(CLI)
    except ChunkerError as e:
        print(f"Chunker Error: {e}")
        sys.exit(1)
    except IndexerError as e:
        print(f"Indexer Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
