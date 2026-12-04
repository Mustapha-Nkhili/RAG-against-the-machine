class RAGError(Exception):
    pass


class CLIError(RAGError):
    pass


class IndexerError(RAGError):
    pass


class RetrieverError(RAGError):
    pass


class GeneratorError(RAGError):
    pass


class ChunkerError(RAGError):
    pass


class StorageError(RAGError):
    pass
