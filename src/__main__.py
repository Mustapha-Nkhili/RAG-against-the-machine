import sys

import fire

from .cli import CLI
from .errors import RAGError


def main() -> None:
    try:
        fire.Fire(CLI)
    except RAGError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("Keyboard Interrupt detected", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
