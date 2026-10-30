import sys

from .chunker import Chunker, ChunkerError

def main():
    try:
        chunker = Chunker()
        chunks = chunker.character_text_splitter("./data/raw/vllm-0.10.1/docs/README.md", 2000)

        for chunk in chunks:
            print(chunk.file_path)
            print(chunk.first_character_index)
            print(chunk.last_character_index)

    except ChunkerError as e:
        print(f"Chunker Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
	main()
