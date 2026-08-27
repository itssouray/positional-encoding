import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.preprocessing.preprocessing import Preprocessing


corpus_path = Path("data/raw/en_30k.txt")

with corpus_path.open("r", encoding="utf-8") as file:
    sentences = [
        line.strip()
        for line in file
        if line.strip()
    ]


preprocessor = Preprocessing(sentences)


print("Number of sentences:", len(sentences))
print("Vocabulary size:", preprocessor.vocabulary_size())


sentence = sentences[0]

tokens = sentence.split()
token_ids = preprocessor.encode(sentence)
sequence_length = preprocessor.sequence_length(sentence)


print("\nFirst sentence:")
print(sentence)

print("\nTokens:")
print(tokens)

print("\nToken IDs:")
print(token_ids)

print("\nSequence length:")
print(sequence_length)