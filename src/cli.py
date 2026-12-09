import os
from pathlib import Path

import bm25s
from tqdm import tqdm

from .chunker import SUPPORTED_EXTENSIONS, Chunker
from .errors import (
    ChunkerError,
    CLIError,
    GeneratorError,
    IndexerError,
    RetrieverError,
    StorageError,
)
from .evaluator import question_recall
from .models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from .retriever import Retriever
from .storage import (
    load_dataset,
    load_search_results,
    save_answers,
    save_chunks,
    save_search_results,
)
from .tokenizer import tokenize


def _relative(file: Path) -> str:
    """Convert a file path into a POSIX path relative to the current directory.

    Falls back to the input path in POSIX format if the file is outside the
    current working directory.

    Args:
        file: Path to convert.

    Returns:
        A forward-slash separated relative path string, or the original path
        in POSIX format if it cannot be made relative to `Path.cwd()`.
    """
    absolute_path = Path(os.path.abspath(file))
    try:
        return absolute_path.relative_to(Path().cwd()).as_posix()
    except ValueError:
        return file.as_posix()


class CLI:
    """Exposes command-line commands for indexing, searching, answering,
    and evaluating."""

    def index(
        self,
        max_chunk_size: int = 2000,
        raw_dir: str = "data/raw",
        index_dir: str = "data/processed",
    ) -> None:
        """Chunk raw files, build a BM25 search index, and save both to disk.

        Args:
            max_chunk_size: Maximum character length per chunk (1 to 2000).
            raw_dir: Directory containing raw source files to index.
            index_dir: Directory where the BM25 index and `chunks.json` are
                written.

        Raises:
            IndexerError: If `max_chunk_size` is out of bounds, `raw_dir` does
                not exist, no supported files or valid chunks are found, or
                writing the index to disk fails.
        """
        if (
            not isinstance(max_chunk_size, int)
            or isinstance(max_chunk_size, bool)
            or not 200 <= max_chunk_size <= 2000
        ):
            raise IndexerError(
                "Indexer Error: max_chunk_size must be an integer "
                "from 200 to 2000"
            )

        raw_dir_path = Path(raw_dir)
        index_dir_path = Path(index_dir)

        if not raw_dir_path.is_dir():
            raise IndexerError(f"Indexer Error: folder not found: {raw_dir}")

        files = sorted(
            f
            for f in raw_dir_path.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            raise IndexerError(
                f"Indexer Error: no supported file found under {raw_dir}"
            )

        chunker = Chunker()
        chunks = []
        for file in tqdm(files, desc="Chunking", unit="file"):
            try:
                file_chunks = chunker.chunk_file(
                    _relative(file), max_chunk_size
                )
                chunks.extend(file_chunks)
            except ChunkerError as e:
                tqdm.write(f"{file} SKIPPED: {e}")
                continue

        if not chunks:
            raise IndexerError("Indexer Error: no valid chunks exist on data")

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
            raise IndexerError(
                f"Indexer Error: cannot write index to {index_dir_path}: {e}"
            )

        print(f"Ingestion complete! Indices saved under {index_dir_path}/")

    def search(
        self,
        query: str,
        k: int,
        index_dir: str = "data/processed",
        save_directory: str | None = None,
    ) -> None:
        """Retrieve the top-`k` relevant chunks for a single query.

        Prints ranked results to the console or saves them to
        `search_result.json` when `save_directory` is given.

        Args:
            query: Search query string.
            k: Number of top sources to retrieve (must be positive).
            index_dir: Directory containing the saved BM25 index and chunks.
            save_directory: Optional directory to write `search_result.json`.

        Raises:
            CLIError: If `query` is empty, `k` is not a positive integer, or
                retrieval fails.
        """
        query = str(query).strip()
        if not query:
            raise CLIError("Search Error: the query is empty")

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise CLIError("Search Error: k must be a positive integer")

        try:
            retriever = Retriever(Path(index_dir))
            sources = retriever.search(query, k)
        except RetrieverError as e:
            raise CLIError(f"Search Error: retrieval failed: {e}")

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
            for rank, src in enumerate(sources, start=1):
                print(
                    f"{rank}. {src.file_path} "
                    f"[{src.first_character_index}:{src.last_character_index}]"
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
        """Run retrieval across all questions in a dataset and save results.

        Args:
            dataset_path: Path to the input dataset JSON file.
            k: Number of top sources to retrieve per question.
            save_directory: Directory where the output JSON file is saved using
                the input dataset's filename.
            index_dir: Directory containing the saved BM25 index and chunks.

        Raises:
            CLIError: If `k` is not a positive integer, loading the dataset
                fails, or retrieval fails.
        """
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise CLIError("Search Error: k must be a positive integer")

        try:
            dataset = load_dataset(Path(dataset_path))
            retriever = Retriever(Path(index_dir))
        except RetrieverError as e:
            raise CLIError(f"Search Dataset Error: retrieval failed: {e}")
        except StorageError as e:
            raise CLIError(
                f"Search Dataset Error: failed to load dataset: {e}"
            )

        results = StudentSearchResults(
            search_results=[
                MinimalSearchResults(
                    question_id=q.question_id,
                    question=q.question,
                    retrieved_sources=retriever.search(q.question, k),
                )
                for q in tqdm(
                    dataset.rag_questions, desc="Searching", unit="q"
                )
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
        """Retrieve relevant chunks and generate an answer for a single query.

        Prints the generated answer to the console or saves both sources and
        answer to `answer_result.json` when `save_directory` is given.

        Args:
            query: Question to answer.
            k: Number of top sources to retrieve as context.
            index_dir: Directory containing the saved BM25 index and chunks.
            save_directory: Optional directory to write `answer_result.json`.

        Raises:
            CLIError: If `query` is empty, `k` is not a positive integer,
                retrieval fails, or answer generation fails.
        """
        query = str(query).strip()
        if not query:
            raise CLIError("Answer Error: the query is empty")

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise CLIError("Answer Error: k must be a positive integer")

        try:
            retriever = Retriever(Path(index_dir))
            sources = retriever.search(query, k)
        except RetrieverError as e:
            raise CLIError(f"Answer Error: retrieval failed: {e}")

        if not sources:
            print("No relevant sources found, cannot answer this query")
            return

        from .generator import AnswerGenerator

        try:
            text = AnswerGenerator().generate(query, sources)
        except GeneratorError as e:
            raise CLIError(f"Answer Error: {e}")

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
        """Generate and save answers for all questions in
            a search results file.

        Uses the top `context_k` retrieved sources per question as context. If
        generation fails or is interrupted partway through, any answers already
        generated are saved to a `.partial.json` file.

        Args:
            student_search_results_path: Path to the saved search results JSON
                file.
            save_directory: Directory where the answered results JSON file is
                written, keeping the input filename (or adding `.partial.json`
                if interrupted).
            context_k: Number of top retrieved sources to pass as context per
                question (must be positive).

        Raises:
            CLIError: If `context_k` is not a positive integer, loading the
                search results fails, interrupted by user,
                answer generation fails before any answers
                are produced, or saving answers of completed
                run fails.
        """
        if (
            not isinstance(context_k, int)
            or isinstance(context_k, bool)
            or context_k <= 0
        ):
            raise CLIError(
                "Answer Dataset Error: context_k must be a positive integer"
            )

        try:
            data = load_search_results(Path(student_search_results_path))
        except StorageError as e:
            raise CLIError(f"Answer Dataset Error: {e}")

        from .generator import AnswerGenerator

        generator = AnswerGenerator()
        answers: list[MinimalAnswer] = []
        total = len(data.search_results)
        print(f"Loaded {total} questions")

        completed = False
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
            completed = True
        except GeneratorError as e:
            raise CLIError(f"Answer Dataset Error: {e}")
        except KeyboardInterrupt:
            raise CLIError(
                "Answer Dataset Error: Keyboard Interrupt detected"
            )
        finally:
            if answers:
                filename = Path(student_search_results_path).name
                if not completed:
                    tqdm.write("trying to save the generated answers")
                    filename = f"{Path(filename).stem}.partial.json"

                result = StudentSearchResultsAndAnswer(
                    search_results=answers, k=data.k
                )
                path = Path(save_directory) / filename
                try:
                    save_answers(result, path)
                    print(
                        f"Saved student_search_results_and_answer to {path}"
                    )
                except StorageError as e:
                    if completed:
                        raise CLIError(
                            f"Answer Dataset Error: could not save answers {e}"
                        )
                    tqdm.write(f"Could not save partial answers: {e}")
            else:
                print("No answer generated, nothing saved")

    def evaluate(
        self, student_search_results_path: str, dataset_path: str
    ) -> None:
        """Calculate and print average Recall@k scores against
            ground-truth sources.

        Compares retrieved sources in `student_search_results_path` against
        answered questions in `dataset_path` at cutoffs `k` in `[1, 3, 5, 10]`.

        Args:
            student_search_results_path: Path to the saved search results JSON
                file to evaluate.
            dataset_path: Path to the ground-truth dataset JSON file containing
                answered questions.

        Raises:
            CLIError: If loading either file fails, the dataset contains no
                answered questions, or no matching `question_id` entries exist
                between the two files.
        """
        try:
            search_path = Path(student_search_results_path)
            search_result = load_search_results(search_path)
            dataset = load_dataset(Path(dataset_path))
        except StorageError as e:
            raise CLIError(f"Evaluate Error: {e}")

        truth_by_id: dict[str, list[MinimalSource]] = {}
        for q in dataset.rag_questions:
            if isinstance(q, AnsweredQuestion):
                truth_by_id[q.question_id] = q.sources

        if not truth_by_id:
            raise CLIError(
                "Evaluate Error: dataset has no answered questions"
            )

        ks = [1, 3, 5, 10]
        totals: dict[int, float] = {k: 0.0 for k in ks}
        counted = 0

        for item in search_result.search_results:
            truth = truth_by_id.get(item.question_id)
            if truth is None:
                continue
            counted += 1
            for k in ks:
                totals[k] += question_recall(
                    item.retrieved_sources[:k], truth
                )

        if counted == 0:
            raise CLIError(
                "Evaluate Error: no matching question_id between the files"
            )

        for k in ks:
            print(f"Recall@{k}: {totals[k] / counted:.3f}")
