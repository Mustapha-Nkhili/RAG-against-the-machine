import re

import Stemmer

WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
stemmer = Stemmer.Stemmer("english")


def tokenize(text: str) -> list[str]:
    """Extract, split, and stem identifier and word tokens for BM25 search.

    Finds alphanumeric identifiers and numbers, keeps each full lowercased
    token, and splits camelCase or snake_case identifiers into sub-parts of
    at least 3 characters before applying English stemming.

    Args:
        text: Input text or source code to tokenize.

    Returns:
        A list of lowercased, stemmed token strings.
    """
    tokens: list[str] = []

    for word in WORD.findall(text):
        whole = word.lower()
        tokens.append(whole)
        parts = [p.lower() for p in PARTS.findall(word)]
        if len(parts) > 1 or (parts and parts[0] != whole):
            tokens.extend(p for p in parts if len(p) >= 3)
    result: list[str] = stemmer.stemWords(tokens)
    return result
