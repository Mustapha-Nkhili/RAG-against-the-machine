import sys

from .chunker import Chunker, ChunkerError


def main():
    try:
        chunker = Chunker()
        with open("./hi.md") as file:
            text = file.read()

        markdown_headers_indexes = chunker.find_markdown_cut_points(text)

        print(markdown_headers_indexes)
        ranges = chunker.get_ranges(text, markdown_headers_indexes)
        for item in ranges:
            print(item)

    except ChunkerError as e:
        print(f"Chunker Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
