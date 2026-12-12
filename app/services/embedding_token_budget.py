from typing import Any


class EmbeddingTokenBudget:
    """Measure complete E5 passage inputs against the configured token budget."""

    def __init__(self, tokenizer: Any, max_tokens: int) -> None:
        self._tokenizer = tokenizer
        self._max_tokens = max_tokens
        self._special_token_count = self._special_tokens()

    def fits_passage(self, text: str) -> bool:
        """Return whether the contextualized text fits after E5 input decoration."""
        return self.count_passage_tokens(text) <= self._max_tokens

    def count_passage_tokens(self, text: str) -> int:
        """Count passage prefix, content, and tokenizer-added special tokens."""
        return self._tokenizer.count_tokens(f"passage: {text}") + self._special_token_count

    def _special_tokens(self) -> int:
        get_tokenizer = getattr(self._tokenizer, "get_tokenizer", None)
        if not callable(get_tokenizer):
            return 0
        return int(get_tokenizer().num_special_tokens_to_add(pair=False))
