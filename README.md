_This project has been created as part of the 42 curriculum._

# RAG against the machine

## Description

A Retrieval-Augmented Generation (RAG) system that answers questions about a codebase, here the [vLLM](https://github.com/vllm-project/vllm) repository (`data/raw/vllm-0.10.1`).

A language model only knows what it was trained on. Instead of retraining it, this project lets a small local model (`Qwen/Qwen3-0.6B`) look up evidence at answer time. The pipeline:

1. **Indexing**: split the repository's files into chunks and build a BM25 index.
2. **Retrieving**: for a question, return the top-k most relevant source locations (`file_path`, `first_character_index`, `last_character_index`).
3. **Augmenting**: read the retrieved spans and fit them in the model's token budget.
4. **Generating**: produce a grounded answer from that context.

Retrieval quality is measured with **recall@k** (a source is found when a retrieved span is in the same file and overlaps it with IoU >= 0.05).

**Targets:** recall@5 >= 80 % on docs questions, >= 50 % on code questions; indexing <= 5 min; 200 questions searched in <= 90 s.

## Instructions

### Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (the only supported package manager)
- Several GB of free disk space (torch + model weights)

### Installation

```bash
make install        # runs `uv sync`
```

Place the vLLM repository under `data/raw/` and the question datasets under `data/datasets/UnansweredQuestions/` and `data/datasets/AnsweredQuestions/`.

### Makefile rules

|Rule|Description|
|---|---|
|`make install`|Install dependencies with `uv sync`|
|`make run ARGS="..."`|Run `python -m src` with the given arguments|
|`make debug ARGS="..."`|Run under `pdb`|
|`make clean`|Remove `__pycache__` and `.mypy_cache`|
|`make lint`|Run `flake8` and `mypy` with the required flags|

### CLI

Every command is invoked as `uv run python -m src <command> [options]`.

|Command|Purpose|
|---|---|
|`index --max_chunk_size 2000`|Chunk `data/raw/` and build the index in `data/processed/`|
|`search "<query>" --k 10`|Top-k sources for one query|
|`search_dataset --dataset_path P --k 10 --save_directory D`|Batch retrieval, writes a `StudentSearchResults` JSON|
|`answer "<query>" --k 5`|Retrieve then answer one query|
|`answer_dataset --student_search_results_path P --save_directory D`|Generate answers, writes a `StudentSearchResultsAndAnswer` JSON|
|`evaluate --student_search_results_path P --dataset_path P`|Print recall@1/3/5/10 against a ground-truth dataset|

Optional arguments: `--raw_dir`, `--index_dir` (index/search/answer), `--context_k` (answer_dataset), `--save_directory` (search/answer, single query). No path is hard-coded.

## Example usage

```bash
# 1. Build the index
uv run python -m src index --max_chunk_size 2000

# 2. Single query
uv run python -m src search "How to configure the OpenAI server?" --k 5
uv run python -m src answer "How to configure the OpenAI server?" --k 5

# 3. Search a whole dataset
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

# 4. Self-evaluation (recall@k)
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

# 5. Generate answers
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

Degenerate inputs (empty query, `k=0`, missing files, malformed JSON, invalid `max_chunk_size`) produce a clear error message and exit code 1.

## System architecture

```
 data/raw/ ──► Chunker ──► chunks.json ─┐
                 │                      ├──► data/processed/
                 └─► Tokenizer ──► BM25 ┘
                                          
 question ──► Tokenizer ──► Retriever (BM25) ──► top-k MinimalSource
                                                     │
                                  read spans from disk, token budget
                                                     ▼
                                       AnswerGenerator (Qwen3-0.6B)
                                                     ▼
                                              answer JSON
```

|Module|Role|
|---|---|
|`src/chunker.py`|Format-aware chunking (Python / Markdown / text)|
|`src/tokenizer.py`|Identifier-aware tokenizer + stemming for BM25|
|`src/retriever.py`|Loads the BM25 index and chunks, ranks chunks for a query|
|`src/generator.py`|Builds the context and generates answers with Qwen3-0.6B|
|`src/storage.py`|JSON load/save with validation|
|`src/models.py`|Pydantic data models exchanged between stages|
|`src/evaluator.py`|IoU and recall@k computation|
|`src/cli.py` / `src/__main__.py`|Fire CLI and top-level error handling|
|`src/errors.py`|Exception hierarchy (`RAGError` and subclasses)|

## Chunking strategy

Chunks never exceed `--max_chunk_size` (default 2000 character, accepted range 200 to 2000, because the grader rejects any source longer than 2000). Each chunk keeps its exact character range in the original file, so results map straight to `MinimalSource`.

- **Python (`.py`)**: the file is parsed with `ast`. Start offsets of top-level functions and classes (including their decorators) become cut points. Classes larger than the limit are descended into so their methods become separate chunks. If parsing fails, the file falls back to generic splitting.
- **Markdown (`.md`)**: cut at ATX headings (`#` to `######`), ignoring headings inside fenced code blocks. Each chunk gets a **heading breadcrumb** (e.g. `Serving > OpenAI server > Options`) stored in `context` and indexed together with the text.
- **Text (`.txt`)**: split directly by size.
- **Oversized ranges** are subdivided preferring a paragraph break (`\n\n`), then a line break (`\n`), in the second half of the window, else a hard cut. Whitespace-only chunks are dropped.

Supported extensions: `.py`, `.md`, `.txt`.

## Retrieval method

**BM25** (via `bm25s`), over a custom tokenizer designed for code and docs:

- Extracts identifiers and numbers with a regex.
- Keeps the **whole lowercased identifier** (so exact identifier queries match).
- Also splits camelCase / snake_case into **sub-words** of at least 3 characters (so natural-language questions match identifiers).
- Applies English stemming (PyStemmer).
- The indexed text of a chunk is `file_path + context + text`, so file names and Markdown headings are searchable too.

At query time the question goes through the same tokenizer, BM25 scores all chunks, and the top-k chunks with a positive score are returned in rank order. BM25 runs with the default `bm25s` parameters (no `k1`/`b` tuning) the recall gains came from the tokenizer and from what is indexed, not from parameter tuning.

## Answer generation

- Model: `Qwen/Qwen3-0.6B`, loaded lazily (float32, CPU-friendly).
- Retrieved spans are read from disk and added as numbered blocks `[i] file_path` + snippet until a context budget of 3000 tokens is reached.
- Chat template with thinking disabled, greedy decoding, `max_new_tokens=256`, `repetition_penalty=1.05`.
- The system prompt forces the model to answer only from the context, to cite file names or identifiers, and to say so when the context lacks the answer.
- `answer_dataset` is fail-fast: on a generation error it stops and saves the answers already produced to `<name>.partial.json`.

## Performance analysis

### Retrieval experiments

Each row adds one change on top of the previous one (recall in %, evaluated with `evaluate` on the public docs and code datasets):

| Experiment                                        | Docs R@1 | Docs R@3 | Docs R@5 | Docs R@10 | Code R@1 | Code R@3 | Code R@5 | Code R@10 |
| ------------------------------------------------- | -------- | -------- | -------- | --------- | -------- | -------- | -------- | --------- |
| Baseline (raw `chunk.text`)                       | 52.0     | 70.0     | 76.0     | 78.0      | 42.4     | 61.6     | 65.7     | 74.7      |
| + Prepend `file_path` to tokens                   | 54.0     | 71.0     | 76.0     | 82.0      | 46.5     | 73.7     | 80.8     | 85.9      |
| + `bm25s.tokenize` (stopwords + stemmer)          | 54.0     | 76.0     | 79.0     | 84.0      | 38.4     | 56.6     | 61.6     | 66.7      |
| + Custom tokenizer + PyStemmer                    | 56.0     | 73.0     | 79.0     | 86.0      | 49.5     | 74.7     | 80.8     | 83.8      |
| + Markdown heading breadcrumb context (**final**) | **60.0** | **78.0** | **83.0** | **88.0**  | **50.5** | **74.7** | **80.8** | **83.8**  |

**Final result: Docs R@5 = 83 % (target 80 %), Code R@5 = 80.8 % (target 50 %).**

What each step taught us:

- **Prepending `file_path`**: biggest gain on code (R@5 65.7 -> 80.8). File and module names are strong signals for code questions.
- **Default `bm25s.tokenize`**: helped docs slightly but hurt code badly (R@5 80.8 -> 61.6). Stopword removal and its tokenization discard or break identifiers such as `max_model_len`.
- **Custom tokenizer + PyStemmer**: recovers the code recall (R@5 back to 80.8) and keeps the docs gain, because it keeps whole identifiers and also their sub-words.
- **Heading breadcrumbs**: a pure docs improvement (R@5 79 -> 83, R@1 56 -> 60), with no effect on code since it only applies to Markdown.

### Other metrics

| Metric                       | Result | Target   |
| ---------------------------- | ------ | -------- |
| Indexing time (whole corpus) | 9 s    | <= 5 min |
| Search time, 200 questions   | 1 s    | <= 90 s  |

### Effect of `--max_chunk_size`

| max_chunk_size | Docs R@5 | Code R@5 | Chunks |
| -------------- | -------- | -------- | ------ |
| 200            | 83.0%    | 77.8%    | 128429 |
| 600            | 84.0%    | 82.8%    | 49456  |
| 1000           | 84.0%    | 79.8%    | 34944  |
| 2000 (default) | 83.0%    | 80.8%    | 24400  |

## Design decisions

- **BM25 over TF-IDF**: built-in document length normalisation and term-frequency saturation, which suits chunks of very different sizes.
- **Identifier-aware tokenizer**: questions paraphrase ideas or quote identifiers verbatim, keeping both the full identifier and its sub-words allows both.
- **AST-based Python chunking**: chunks align with functions/classes, which are the natural unit of answer in code questions.
- **Heading breadcrumbs**: a Markdown section often makes no sense without its parents, adding them to the indexed text raised docs R@5 from 79 % to 83 %.
- **File path in the indexed text**: raised code R@5 from 65.7 % to 80.8 %.
- **Measured, not guessed**: every retrieval change was kept or rejected based on recall@k on both datasets (see the experiments table).
- **Character spans, not copies**: the index stores offsets, the generator re-reads the exact span from disk, so output sources always match the corpus.
- **Pydantic models** for all inter-stage data, **custom exception hierarchy** (`RAGError`) caught only in `__main__.py` for a single clean exit path.
- **Lazy model loading**: search-only commands never import torch/transformers.
- **Fail-fast generation** with partial save, instead of silently skipping questions.

## Challenges faced

- _Docs recall below target at first_ (76 % R@5 at baseline): solved by prepending the file path, using a custom tokenizer, and adding heading breadcrumbs (83 %).
- _Off-the-shelf tokenization hurt code_: `bm25s.tokenize` dropped code R@5 from 80.8 % to 61.6 %, which led to writing the identifier-aware tokenizer.
- _Natural-language questions vs. identifiers_: solved with the dual tokenizer.
- _Chunk size cap_: any span over 2000 characters invalidates the whole output, so every splitting path enforces the limit.
- _Small-model limits_: Qwen3-0.6B reasons poorly, so a strict prompt and a bounded context were used to keep answers grounded.

## Resources

- What is retrieval-augmented generation (RAG)? article:  https://github.com/resources/articles/software-development-with-retrieval-augmentation-generation-rag
- BM25 (Robertson & Zaragoza, "The Probabilistic Relevance Framework"): https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf
- `bm25s`: https://github.com/xhluca/bm25s
- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B
- Python Fire: https://github.com/google/python-fire
- Pydantic: https://docs.pydantic.dev
