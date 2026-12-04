import re

import Stemmer

WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
stemmer = Stemmer.Stemmer("english")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []

    for word in WORD.findall(text):
        whole = word.lower()
        tokens.append(whole)
        parts = [p.lower() for p in PARTS.findall(word)]
        if len(parts) > 1 or (parts and parts[0] != whole):
            tokens.extend(p for p in parts if len(p) >= 3)
    return stemmer.stemWords(tokens)
