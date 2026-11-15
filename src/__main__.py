import sys
import time

import fire

from .chunker import ChunkerError
from .cli import CLI


def main() -> None:
    try:
        fire.Fire(CLI)
    except ChunkerError as e:
        print(f"Chunker Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    start_time = time.perf_counter()
    main()

    print(f"Execution time: {time.perf_counter() - start_time:.6f} seconds")
