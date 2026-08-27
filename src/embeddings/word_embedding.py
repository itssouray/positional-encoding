from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor


class Embedding:
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 512,
        learning_rate: float = 0.001,
    ) -> None:
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.learning_rate = learning_rate

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.embedding_matrix = torch.nn.Parameter(
            torch.randn(
                vocab_size,
                embedding_dim,
                device=self.device,
            )
        )

        self.output_matrix = torch.nn.Parameter(
            torch.randn(
                vocab_size,
                embedding_dim,
                device=self.device,
            )
        )

        self.optimizer = torch.optim.Adam(
            [
                self.embedding_matrix,
                self.output_matrix,
            ],
            lr=self.learning_rate,
        )

    def forward(
        self,
        target_ids: Tensor,
    ) -> Tensor:
        target_ids = target_ids.to(self.device)

        target_embeddings = self.embedding_matrix[target_ids]

        scores = target_embeddings @ self.output_matrix.T

        return scores

    def create_training_pairs(
        self,
        token_ids: Sequence[int],
        window_size: int = 2,
    ) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []

        for target_position in range(len(token_ids)):
            start = max(
                0,
                target_position - window_size,
            )

            end = min(
                len(token_ids),
                target_position + window_size + 1,
            )

            target_id = token_ids[target_position]

            for context_position in range(start, end):
                if context_position == target_position:
                    continue

                context_id = token_ids[context_position]

                pairs.append(
                    (target_id, context_id)
                )

        return pairs

    def train(
        self,
        tokenized_sentences: Sequence[Sequence[int]],
        window_size: int = 2,
        epochs: int = 10,
        batch_size: int = 512,
    ) -> None:
        for epoch in range(epochs):
            total_loss = 0.0
            total_pairs = 0

            for sentence in tokenized_sentences:
                training_pairs = self.create_training_pairs(
                    sentence,
                    window_size,
                )

                for start in range(
                    0,
                    len(training_pairs),
                    batch_size,
                ):
                    batch = training_pairs[
                        start:start + batch_size
                    ]

                    target_ids = torch.tensor(
                        [pair[0] for pair in batch],
                        dtype=torch.long,
                        device=self.device,
                    )

                    context_ids = torch.tensor(
                        [pair[1] for pair in batch],
                        dtype=torch.long,
                        device=self.device,
                    )

                    # Forward
                    scores = self.forward(target_ids)

                    # Loss
                    loss = torch.nn.functional.cross_entropy(
                        scores,
                        context_ids,
                    )

                    # Backward + update
                    self.optimizer.zero_grad()

                    loss.backward()

                    self.optimizer.step()

                    batch_size_actual = len(batch)

                    total_loss += (
                        loss.item() * batch_size_actual
                    )

                    total_pairs += batch_size_actual

            average_loss = total_loss / total_pairs

            print(
                f"Epoch {epoch + 1:4d} | "
                f"Loss: {average_loss:.4f}"
            )

            self.save()

    def lookup(
        self,
        token_ids: Sequence[int],
    ) -> Tensor:
        token_ids_tensor = torch.tensor(
            token_ids,
            dtype=torch.long,
            device=self.device,
        )

        return self.embedding_matrix[
            token_ids_tensor
        ].detach()

    def save(
        self,
        path: str = "data/processed/embeddings.pt",
    ) -> None:
        output_path = Path(path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        torch.save(
            self.embedding_matrix.detach().cpu(),
            output_path,
        )

        print(
            f"Embeddings saved to: {output_path}"
        )