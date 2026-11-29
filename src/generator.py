from .models import MinimalSource

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_CONTEXT_TOKENS = 3000


def read_source_text(source: MinimalSource) -> str:
    try:
        with open(source.file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return ""

    start = source.first_character_index
    end = source.last_character_index + 1
    return text[start:end]


class AnswerGenerator:
    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=torch.float32,
        )

    def _build_context(self, sources: list[MinimalSource]) -> str:
        self._load()
        if self._tokenizer is None:
            return ""

        parts: list[str] = []
        used = 0
        for i, src in enumerate(sources, 1):
            snippet = read_source_text(src).strip()
            if not snippet:
                continue
            block = f"[{i}] {src.file_path}\n{snippet}\n"
            tokens = self._tokenizer.encode(block)
            if used + len(tokens) > MAX_CONTEXT_TOKENS:
                if not parts:
                    cut = self._tokenizer.decode(tokens[:MAX_CONTEXT_TOKENS])
                    parts.append(cut)
                break
            parts.append(block)
            used += len(tokens)
        return "\n".join(parts)
