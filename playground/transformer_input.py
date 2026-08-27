import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent

if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

import torch

from src.preprocessing.preprocessing import Preprocessing
from src.embeddings.word_embedding import Embedding
from src.positional_encoding.positional_encoding import PositionalEncoding
from src.addition.addition import EmbeddingPositionalAddition


# --------------------------------------------------
# Paths
# --------------------------------------------------

corpus_path = Path("data/raw/en_30k.txt")
processed_path = Path("data/processed")

processed_path.mkdir(
    parents=True,
    exist_ok=True,
)


# --------------------------------------------------
# Load corpus
# --------------------------------------------------

with corpus_path.open(
    "r",
    encoding="utf-8",
) as file:
    sentences = [
        line.strip()
        for line in file
        if line.strip()
    ]


print(
    "Number of sentences:",
    len(sentences),
)


# --------------------------------------------------
# Preprocessing
# --------------------------------------------------

preprocessor = Preprocessing(sentences)

vocab_size = preprocessor.vocabulary_size()

print(
    "Vocabulary size:",
    vocab_size,
)


tokenized_sentences = [
    preprocessor.encode(sentence)
    for sentence in sentences
]


# --------------------------------------------------
# Embedding
# --------------------------------------------------

embedding = Embedding(
    vocab_size=vocab_size,
    embedding_dim=512,
)

embedding.embedding_matrix.data = torch.load(
    processed_path / "embeddings.pt",
    map_location=embedding.device,
)


# --------------------------------------------------
# Addition
# --------------------------------------------------

addition = EmbeddingPositionalAddition()


# --------------------------------------------------
# Process entire corpus
# --------------------------------------------------

all_embeddings = []
all_positional_encodings = []
all_transformer_inputs = []


for index, token_ids in enumerate(tokenized_sentences):

    # Token embeddings
    token_embeddings = embedding.lookup(
        token_ids
    )

    # Positional encoding
    positional_encoding = PositionalEncoding(
        seq_len=len(token_ids),
        d_model=512,
    )

    pe = positional_encoding.pe.to(
        embedding.device
    )

    # Final Transformer input
    transformer_input = addition.forward(
        token_embeddings,
        pe,
    )

    # Move everything to CPU before storing
    all_embeddings.append(
        token_embeddings.cpu()
    )

    all_positional_encodings.append(
        pe.cpu()
    )

    all_transformer_inputs.append(
        transformer_input.cpu()
    )

    if (index + 1) % 500 == 0:
        print(
            f"Processed {index + 1}/{len(sentences)} sentences"
        )


# --------------------------------------------------
# Save embeddings
# --------------------------------------------------

torch.save(
    all_embeddings,
    processed_path / "embeddings.pt",
)


# --------------------------------------------------
# Save positional encodings
# --------------------------------------------------

torch.save(
    all_positional_encodings,
    processed_path / "positional_encodings.pt",
)


# --------------------------------------------------
# Save Transformer inputs
# --------------------------------------------------

torch.save(
    all_transformer_inputs,
    processed_path / "transformer_inputs.pt",
)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\nProcessing complete.")

print(
    "Embeddings saved to:",
    processed_path / "embeddings.pt",
)

print(
    "Positional encodings saved to:",
    processed_path / "positional_encodings.pt",
)

print(
    "Transformer inputs saved to:",
    processed_path / "transformer_inputs.pt",
)