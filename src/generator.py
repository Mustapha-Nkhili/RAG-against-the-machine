from typing import Any

from .errors import GeneratorError
from .models import MinimalSource

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_CONTEXT_TOKENS = 3000
MAX_NEW_TOKENS = 256

SYSTEM_PROMPT = (
    "You are an assistant that answers questions about the vLLM codebase. "
    "Answer ONLY using the provided context snippets. "
    "If the context does not contain the answer, say you could not find it "
    "in the provided sources. mention file names "
    "or identifiers when useful. Do not invent APIs, options or values. "
    "Answer the question using only the context. "
    "If the context does not directly answer it, "
    "say so instead of describing unrelated content."
)


def read_source_text(source: MinimalSource) -> str:
    """Read and return the character slice specified by a `MinimalSource`.

    Args:
        source: Source span containing the file path and inclusive start/end
            character indices.

    Returns:
        The extracted text slice, or an empty string if the file cannot be
        read.
    """
    try:
        with open(
            source.file_path,
            "r",
            encoding="utf-8",
            errors="replace",
            newline="",
        ) as f:
            text = f.read()
    except OSError:
        return ""

    start = source.first_character_index
    end = source.last_character_index + 1
    return text[start:end]


class AnswerGenerator:
    """Generates answers to questions using a Hugging Face LLM."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        """Initialize the generator without loading model weights immediately.

        Args:
            model_name: Hugging Face model identifier or local path to load on
                first use.
        """
        self.model_name = model_name
        self._tokenizer: Any = None
        self._model: Any = None

    def _load(self) -> None:
        """Lazily load the tokenizer and causal language model into memory."""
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
        """Format retrieved source snippets into a token-bounded
            context string.

        Numbered source blocks are added until `MAX_CONTEXT_TOKENS` is reached.
        If the very first source exceeds the limit, it is truncated to fit.

        Args:
            sources: Ordered list of retrieved source spans.

        Returns:
            A newline-joined string of numbered source snippets.

        Raises:
            GeneratorError: If the tokenizer is not loaded.
        """
        self._load()
        if self._tokenizer is None:
            raise GeneratorError("model not loaded")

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

    def generate(self, question: str, sources: list[MinimalSource]) -> str:
        """Generate an answer to a question grounded in the provided sources.

        Args:
            question: User question to answer.
            sources: Retrieved source spans used as context.

        Returns:
            The generated answer text, or a fallback message if `sources` is
            empty.

        Raises:
            GeneratorError: If `question` is blank, the model fails to load,
                none of the source files can be read, or inference raises an
                exception.
        """
        if not question.strip():
            raise GeneratorError("empty question")
        try:
            self._load()

            if self._tokenizer is None or self._model is None:
                raise GeneratorError("model or tokenizer not loaded")

            if not sources:
                return (
                    "No relevant context was found to answer this question."
                )
            context = self._build_context(sources)
            if not context:
                raise GeneratorError("none of the sources could be read")

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Context:\n{context}\n\n"
                        "Using only the context above, answer this question.\n"
                        f"Question: {question}"
                    ),
                },
            ]
            prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = self._tokenizer(prompt, return_tensors="pt")
            out = self._model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                repetition_penalty=1.05,
            )
            new_tokens = out[0][inputs["input_ids"].shape[1]:]
            text = self._tokenizer.decode(
                new_tokens, skip_special_tokens=True
            )
            answer: str = text.strip()
            return answer
        except GeneratorError:
            raise
        except Exception as e:
            raise GeneratorError(f"Error while generating the answer: {e}")
