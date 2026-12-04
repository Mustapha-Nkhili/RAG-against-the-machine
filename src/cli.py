import os
from pathlib import Path

import bm25s
from tqdm import tqdm

from .chunker import SUPPORTED_EXTENSIONS, Chunker, ChunkerError
from .evaluator import question_recall
from .models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from .retriever import Retriever, RetrieverError
from .storage import (
    StorageError,
    load_dataset,
    load_search_results,
    save_answers,
    save_chunks,
    save_search_results,
)
from .tokenizer import tokenize


def _relative(file: Path) -> str:
    absolute_path = Path(os.path.abspath(file))
    try:
        return absolute_path.relative_to(Path().cwd()).as_posix()
    except ValueError:
        return file.as_posix()


class IndexerError(Exception):
    pass


class CLI:
    def index(
        self,
        max_chunk_size: int = 2000,
        raw_dir: str = "data/raw",
        index_dir: str = "data/processed",
    ) -> None:
        if (
            not isinstance(max_chunk_size, int)
            or isinstance(max_chunk_size, bool)
            or not 1 <= max_chunk_size <= 2000
        ):
            raise IndexerError("max_chunk_size must be an integer from 1 to 2000")

        raw_dir_path = Path(raw_dir)
        index_dir_path = Path(index_dir)

        if not raw_dir_path.is_dir():
            raise IndexerError(f"folder not found: {raw_dir}")

        files = sorted(
            f
            for f in raw_dir_path.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            raise IndexerError(f"no supported file found under {raw_dir}")

        chunker = Chunker()
        chunks = []
        for file in tqdm(files, desc="Chunking", unit="file"):
            try:
                file_chunks = chunker.chunk_file(_relative(file), max_chunk_size)
                chunks.extend(file_chunks)
            except ChunkerError as e:
                tqdm.write(f"{file} SKIPPED: {e}")
                continue

        if not chunks:
            raise IndexerError("no valid chunks exist on data")

        data_tokens = [
            tokenize(f"{c.file_path}\n{c.context}\n{c.text}")
            for c in tqdm(chunks, desc="tokenizing", unit="chunk")
        ]
        try:
            with tqdm(total=3, desc="Building index", unit="step") as bar:
                bar.set_postfix_str("BM25 indexing")
                retriever = bm25s.BM25()
                retriever.index(data_tokens, show_progress=False)
                bar.update()

                bar.set_postfix_str("saving BM25")
                retriever.save(f"{index_dir_path}/bm25")
                bar.update()

                bar.set_postfix_str("saving chunks")
                save_chunks(chunks, Path(f"{index_dir_path}/chunks.json"))
                bar.update()
        except (OSError, StorageError) as e:
            raise IndexerError(f"cannot write index to {index_dir_path}: {e}")

        print(f"Ingestion complete! Indices saved under {index_dir_path}/")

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

        try:
            retriever = Retriever(Path(index_dir))
            sources = retriever.search(query, k)
        except RetrieverError as e:
            print(f"Search Error: retrieval failed: {e}")
            return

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

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = (
            "data/output/search_results_and_answer/UnansweredQuestions"
        ),
        context_k: int = 5,
    ) -> None:
        if (
            not isinstance(context_k, int)
            or isinstance(context_k, bool)
            or context_k <= 0
        ):
            print("Answer Error: context_k must be a positive integer")
            return

        try:
            data = load_search_results(Path(student_search_results_path))
        except StorageError as e:
            print(f"Answer Error: {e}")
            return

        from .generator import AnswerGenerator

        generator = AnswerGenerator()
        answers: list[MinimalAnswer] = []
        total = len(data.search_results)
        interrupted = False
        print(f"Loaded {total} questions")

        try:
            for item in tqdm(data.search_results, desc="Answering", unit="q"):
                text = generator.generate(
                    item.question, item.retrieved_sources[:context_k]
                )
                answers.append(
                    MinimalAnswer(
                        question_id=item.question_id,
                        question=item.question,
                        retrieved_sources=item.retrieved_sources,
                        answer=text,
                    )
                )
        except KeyboardInterrupt:
            interrupted = True
            tqdm.write("Keyboard Interrupt detected")

        if not answers:
            print("No answer generated, nothing saved")
            return

        filename = Path(student_search_results_path).name
        if interrupted:
            filename = f"{Path(filename).stem}.partial.json"

        result = StudentSearchResultsAndAnswer(search_results=answers, k=data.k)
        path = Path(save_directory) / filename
        save_answers(result, path)
        print(f"Saved student_search_results_and_answer to {path}")

    def evaluate(self, student_search_results_path: str, dataset_path: str) -> None:
        try:
            search_result = load_search_results(Path(student_search_results_path))
            dataset = load_dataset(Path(dataset_path))
        except StorageError as e:
            print(f"Evaluate Error: {e}")
            return

        truth_by_id: dict[str, list[MinimalSource]] = {}
        for q in dataset.rag_questions:
            if isinstance(q, AnsweredQuestion):
                truth_by_id[q.question_id] = q.sources

        if not truth_by_id:
            print("Evaluate Error: dataset has no answered questions")
            return

        ks = [1, 3, 5, 10]
        totals: dict[int, float] = {k: 0.0 for k in ks}
        counted = 0

        for item in search_result.search_results:
            truth = truth_by_id.get(item.question_id)
            if truth is None:
                continue
            counted += 1
            for k in ks:
                totals[k] += question_recall(item.retrieved_sources[:k], truth)

        if counted == 0:
            print("Evaluate Error: no matching question_id between the files")
            return

        for k in ks:
            print(f"Recall@{k}: {totals[k] / counted:.3f}")
