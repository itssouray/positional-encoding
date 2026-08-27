import torch
from torch import Tensor


class EmbeddingPositionalAddition:
    def __init__(self) -> None:
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def forward(
        self,
        embeddings: Tensor,
        positional_encoding: Tensor,
    ) -> Tensor:
        embeddings = embeddings.to(self.device)
        positional_encoding = positional_encoding.to(self.device)

        if embeddings.shape != positional_encoding.shape:
            raise ValueError(
                "Embeddings and positional encoding "
                "must have the same shape."
            )

        return embeddings + positional_encoding