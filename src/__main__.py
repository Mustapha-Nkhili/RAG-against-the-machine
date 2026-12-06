import sys

import fire

from .cli import CLI
from .errors import RAGError


def main() -> None:
    """Execute the command-line interface and handle top-level exceptions."""
    try:
        fire.Fire(CLI)
    except RAGError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("Keyboard Interrupt detected", file=sys.stderr)
        sys.exit(1)
    except MemoryError:
        print("Error: Memory allocation failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
