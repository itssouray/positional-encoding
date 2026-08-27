import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

import torch

from src.embeddings.word_embedding import Embedding
from src.preprocessing.preprocessing import Preprocessing


# Load corpus
with open(
    "data/raw/en_30k.txt",
    "r",
    encoding="utf-8",
) as file:
    sentences = [
        line.strip()
        for line in file
        if line.strip()
    ]


# Preprocessing
preprocessor = Preprocessing(sentences)

print("Number of sentences:", len(sentences))
print(
    "Vocabulary size:",
    preprocessor.vocabulary_size(),
)


# Encode entire corpus
tokenized_sentences = [
    preprocessor.encode(sentence)
    for sentence in sentences
]

print(
    "Number of tokenized sentences:",
    len(tokenized_sentences),
)


# Create embedding
embedding = Embedding(
    vocab_size=preprocessor.vocabulary_size(),
    embedding_dim=512,
    learning_rate=0.001,
)


print("\nDevice:", embedding.device)

print(
    "Initial embedding shape:",
    embedding.embedding_matrix.shape,
)


# Train on entire corpus
embedding.train(
    tokenized_sentences=tokenized_sentences,
    window_size=2,
    epochs=10,
    batch_size=512,
)


# Test learned embeddings using the first sentence
sentence = sentences[0]

token_ids = preprocessor.encode(sentence)

embeddings = embedding.lookup(token_ids)


print("\nFirst sentence:")
print(sentence)

print("\nToken IDs:")
print(token_ids)

print("\nLearned embeddings shape:")
print(embeddings.shape)

print("\nFirst token embedding:")
print(embeddings[0])