import sys

from .chunker import Chunker, ChunkerError


def main():
    try:
        chunker = Chunker()
        with open("./data/raw/vllm-0.10.1/docs/design/arch_overview.md") as file:
            text = file.read()

        ranges = chunker.chunk_markdown(text, 2000)
        for rge in ranges:
            print(rge)

    except ChunkerError as e:
        print(f"Chunker Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
