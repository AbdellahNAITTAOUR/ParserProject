from app.services.embedding_token_budget import EmbeddingTokenBudget


class FakeModelTokenizer:
    @staticmethod
    def num_special_tokens_to_add(pair: bool) -> int:
        assert not pair
        return 2


class FakeTokenizer:
    @staticmethod
    def count_tokens(text: str) -> int:
        return len(text.split())

    @staticmethod
    def get_tokenizer() -> FakeModelTokenizer:
        return FakeModelTokenizer()


def test_embedding_token_budget_includes_e5_prefix_and_special_tokens() -> None:
    budget = EmbeddingTokenBudget(FakeTokenizer(), max_tokens=6)

    assert budget.count_passage_tokens("one two three") == 6
    assert budget.fits_passage("one two three")
    assert not budget.fits_passage("one two three four")
