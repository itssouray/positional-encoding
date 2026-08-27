from collections.abc import Sequence

import torch
from torch import Tensor


class Vocabulary:
    def __init__(self, tokens: Sequence[str]) -> None:
        self.token_to_id = {
            token: idx
            for idx, token in enumerate(tokens)
        }

        self.id_to_token = {
            idx: token
            for token, idx in self.token_to_id.items()
        }

    def encode(self, tokens: Sequence[str]) -> list[int]:
        return [
            self.token_to_id[token]
            for token in tokens
        ]

    def decode(self, token_ids: Sequence[int]) -> list[str]:
        return [
            self.id_to_token[token_id]
            for token_id in token_ids
        ]


class Preprocessing:
    def __init__(self, text: Sequence[str]) -> None:
        self.text = text

        self.tokens = self._tokenize()

        unique_tokens = sorted(set(self.tokens))

        self.vocab = Vocabulary(unique_tokens)

    def _tokenize(self) -> list[str]:
        tokens: list[str] = []

        for sentence in self.text:
            sentence_tokens = sentence.split()
            tokens.extend(sentence_tokens)

        return tokens

    def encode(self, sentence: str) -> list[int]:
        tokens = sentence.split()

        return self.vocab.encode(tokens)

    def decode(self, token_ids: Sequence[int]) -> list[str]:
        return self.vocab.decode(token_ids)

    def sequence_length(self, sentence: str) -> int:
        tokens = sentence.split()

        return len(tokens)

    def vocabulary_size(self) -> int:
        return len(self.vocab.token_to_id)