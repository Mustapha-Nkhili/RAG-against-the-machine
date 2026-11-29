from pathlib import Path

import bm25s
from tqdm import tqdm

from .chunker import SUPPORTED_EXTENSIONS, Chunker, ChunkerError
from .models import (
    MinimalAnswer,
    MinimalSearchResults,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from .retriever import Retriever, RetrieverError
from .storage import (
    load_dataset,
    save_answers,
    save_chunks,
    save_search_results,
)
from .tokenizer import tokenize


class IndexerError(Exception):
    pass


class CLI:
    def index(self, max_chunk_size: int = 2000) -> None:
        chunker = Chunker()
        raw_dir = Path("data/raw")
        if not raw_dir.is_dir():
            raise IndexerError(f"folder not found: {raw_dir}")

        files = sorted(
            f
            for f in raw_dir.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            raise IndexerError(f"no supported file found under {raw_dir}")

        chunks = []

        for file in tqdm(files, desc="Chunking", unit="file"):
            try:
                file_chunks = chunker.chunk_file(str(file), max_chunk_size)
                chunks.extend(file_chunks)
            except ChunkerError:
                tqdm.write(f"{file} has an error SKIPPED")
                continue

        if not chunks:
            raise IndexerError("no valid chunks exist on data")

        data_tokens = [
            tokenize(c.text) for c in tqdm(chunks, desc="tokenizing", unit="chunk")
        ]
        with tqdm(total=3, desc="Building index", unit="step") as bar:
            bar.set_postfix_str("BM25 indexing")
            retriever = bm25s.BM25()
            retriever.index(data_tokens, show_progress=False)
            bar.update()

            bar.set_postfix_str("saving BM25")
            retriever.save("data/processed/bm25")
            bar.update()

            bar.set_postfix_str("saving chunks")
            save_chunks(chunks, Path("data/processed/chunks.json"))
            bar.update()

        print("Ingestion complete! Indices saved under data/processed/")

    def search(
        self,
        query: str,
        k: int,
        index_dir: str = "data/processed",
        save_directory: str | None = None,
    ) -> None:
        query = str(query).strip()
        if not query:
            print("Search Error: the query is empty")
            return

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            print("Search Error: k must be a positive integer")
            return

        retriever = Retriever(Path(index_dir))
        sources = retriever.search(query, k)

        if not sources:
            print("No relevant sources found")
            return

        result = StudentSearchResults(
            search_results=[
                MinimalSearchResults(
                    question_id="single_query",
                    question=query,
                    retrieved_sources=sources,
                )
            ],
            k=k,
        )
        if save_directory is None:
            for rank, source in enumerate(sources, start=1):
                print(
                    f"{rank}. {source.file_path} "
                    f"[{source.first_character_index}:{source.last_character_index}]"
                )
        else:
            path = Path(save_directory) / "search_result.json"
            save_search_results(result, path)
            print(f"Saved student_search_results to {path}")

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = "data/output/search_results/UnansweredQuestions",
        index_dir: str = "data/processed",
    ) -> None:
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            print("Search Error: k must be a positive integer")
            return

        dataset = load_dataset(Path(dataset_path))
        retriever = Retriever(Path(index_dir))

        results = StudentSearchResults(
            search_results=[
                MinimalSearchResults(
                    question_id=q.question_id,
                    question=q.question,
                    retrieved_sources=retriever.search(q.question, k),
                )
                for q in tqdm(dataset.rag_questions, desc="Searching", unit="q")
            ],
            k=k,
        )

        path = Path(save_directory) / Path(dataset_path).name
        save_search_results(results, path)
        print(f"Saved student_search_results to {path}")

    def answer(
        self,
        query: str,
        k: int = 5,
        index_dir: str = "data/processed",
        save_directory: str | None = None,
    ) -> None:
        query = str(query).strip()
        if not query:
            print("Answer Error: the query is empty")
            return

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            print("Answer Error: k must be a positive integer")
            return

        try:
            retriever = Retriever(Path(index_dir))
            sources = retriever.search(query, k)
        except RetrieverError as e:
            print(f"Answer Error: retrieval failed: {e}")
            return

        if not sources:
            print("No relevant sources found, cannot answer")
            return

        from .generator import AnswerGenerator

        try:
            text = AnswerGenerator().generate(query, sources)
        except KeyboardInterrupt:
            print("Keyboard Interrupt detected")
            return

        if save_directory is None:
            print(f"Answer:\n{text}\n")
        else:
            result = StudentSearchResultsAndAnswer(
                search_results=[
                    MinimalAnswer(
                        question_id="single_query",
                        question=query,
                        retrieved_sources=sources,
                        answer=text,
                    )
                ],
                k=k,
            )
            path = Path(save_directory) / "answer_result.json"
            save_answers(result, path)
            print(f"Saved student_search_results_and_answer to {path}")
