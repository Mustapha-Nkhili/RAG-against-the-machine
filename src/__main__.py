import sys

from .chunker import Chunker, ChunkerError

def main():
    try:
        chunker = Chunker()
        with open("./hi.md") as file:
            text = file.read()

        markdown_headers_indexes = chunker.find_markdown_cut_points(text)

        print(markdown_headers_indexes)
        for position in markdown_headers_indexes:
            print(text[position:].split("\n")[0])

    except ChunkerError as e:
        print(f"Chunker Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
	main()
