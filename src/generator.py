from .models import MinimalSource


def read_source_text(source: MinimalSource) -> str:
    try:
        with open(source.file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return ""

    start = source.first_character_index
    end = source.last_character_index + 1
    return text[start:end]
