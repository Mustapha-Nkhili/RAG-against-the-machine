class RAGError(Exception):
    """Base exception for all errors raised by the RAG application."""


class CLIError(RAGError):
    """Raised when command-line input validation or command execution fails."""


class IndexerError(RAGError):
    """Raised when document discovery, indexing, or index persistence fails."""


class RetrieverError(RAGError):
    """Raised when loading the search index or retrieving sources fails."""


class GeneratorError(RAGError):
    """Raised when answer generation via the language model fails."""


class ChunkerError(RAGError):
    """Raised when reading a file or splitting its content
    into chunks fails."""


class StorageError(RAGError):
    """Raised when reading or writing JSON datasets, chunks,
    or results fails."""
