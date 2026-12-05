import uuid

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """Reference to a character span within a source file.

    Attributes:
        file_path: Path to the source file.
        first_character_index: Inclusive starting character offset.
        last_character_index: Inclusive ending character offset.
    """

    file_path: str
    first_character_index: int
    last_character_index: int


class Chunk(MinimalSource):
    """Indexed text chunk extracted from a source file.

    Attributes:
        text: Raw text content of the chunk.
        context: Optional structural context, such as a Markdown heading path.
    """

    text: str
    context: str = ""


class MinimalSearchResults(BaseModel):
    """Retrieved source spans for a single query.

    Attributes:
        question_id: Unique identifier of the question.
        question: Text of the search query.
        retrieved_sources: Ranked list of matching source spans.
    """

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class StudentSearchResults(BaseModel):
    """Collection of retrieval results across one or more questions.

    Attributes:
        search_results: Retrieval outputs for each evaluated question.
        k: Maximum number of sources requested per question.
    """

    search_results: list[MinimalSearchResults]
    k: int


class UnansweredQuestion(BaseModel):
    """Evaluation question without ground-truth sources or an answer.

    Attributes:
        question_id: Unique identifier, defaulting to a generated UUID4 string.
        question: Text of the question.
    """

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Evaluation question paired with ground-truth sources and an answer.

    Attributes:
        sources: Ground-truth source spans supporting the answer.
        answer: Reference answer text.
    """

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Container for a dataset of answered or unanswered RAG questions.

    Attributes:
        rag_questions: List of questions included in the dataset.
    """

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalAnswer(MinimalSearchResults):
    """Retrieved source spans paired with a generated answer for a question.

    Attributes:
        answer: Generated answer text grounded in `retrieved_sources`.
    """

    answer: str


class StudentSearchResultsAndAnswer(BaseModel):
    """Collection of retrieval and answer generation outputs across questions.

    Attributes:
        search_results: Answered results for each evaluated question.
        k: Maximum number of sources retrieved per question.
    """

    search_results: list[MinimalAnswer]
    k: int
