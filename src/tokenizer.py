import re

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []

    for word in _WORD.findall(text):
        parts = [p.lower() for p in _PARTS.findall(word)]
        tokens.extend(parts)
        whole = word.lower()
        if len(parts) > 1 or (parts and parts[0] != whole):
            tokens.append(whole)

    return tokens
