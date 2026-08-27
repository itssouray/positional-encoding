# Transformer Positional Encoding

A from-scratch PyTorch implementation and exploration of **Positional Encoding** (specifically sinusoidal positional encoding) for Transformer models. 

This project is dedicated to understanding, implementing, and demonstrating the mathematical mechanics of positional encoding, showing how sequence position information is injected into word embeddings.

---

## Why Positional Encoding is the Core Focus

Unlike recurrent architectures (RNNs) which process tokens sequentially, or convolutional architectures (CNNs) which rely on sliding local windows, the **Transformer architecture processes all tokens in a sequence simultaneously**. 

The core operation of self-attention:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

is **permutation-symmetric** (order-invariant). Shuffling the sequence order permutes the output tokens but does not change their content. Since language meaning is highly dependent on word order (e.g., *"The dog chased the cat"* vs. *"The cat chased the dog"*), injecting position information is essential.

This project isolates and implements the mathematical framework needed to solve this problem.

---

## Mathematical Intuition of Sinusoidal Positional Encoding

The original paper *"Attention Is All You Need"* introduces a deterministic, sinusoidal positional encoding. 

For a token at position $\text{pos}$ and a dimension channel $2i$ (even index) or $2i+1$ (odd index) within a $d_{\text{model}}$-dimensional space:

$$PE(\text{pos}, 2i) = \sin\left(\frac{\text{pos}}{10000^{\frac{2i}{d_{\text{model}}}}}\right)$$

$$PE(\text{pos}, 2i+1) = \cos\left(\frac{\text{pos}}{10000^{\frac{2i}{d_{\text{model}}}}}\right)$$

Where:
* $\text{pos}$ is the index of the word in the sequence ($0 \leq \text{pos} < L$).
* $i$ is the dimension index ($0 \leq i < d_{\text{model}}/2$).
* $d_{\text{model}}$ is the embedding/model dimension (e.g., $512$).

---

### Core Mathematical Properties

#### 1. Multi-Scale Frequency Wavebands
Let the frequency for dimension index $i$ be $\omega_i = \frac{1}{10000^{2i/d_{\text{model}}}}$. 

* The wavelengths ($2\pi / \omega_i$) form a geometric progression from $2\pi$ (when $i=0$, the fastest frequency) to $2\pi \cdot 10000$ (when $i = d_{\text{model}}/2 - 1$, the slowest frequency).
* The first few dimensions toggle rapidly with position, capturing fine-grained local order, while the deeper dimensions change very slowly, capturing global position within long contexts. This is analogous to a binary/gray code counter, but continuous.

#### 2. Linear Translation (Relative Positions)
The authors chose sine and cosine functions because they hypothesized it would allow the model to easily learn relative positions. Specifically, for any fixed offset $k$, the positional encoding at position $\text{pos} + k$ can be represented as a **linear transformation** of the encoding at position $\text{pos}$.

Using the trigonometric identities:
$$\sin(\alpha + \beta) = \sin\alpha\cos\beta + \cos\alpha\sin\beta$$
$$\cos(\alpha + \beta) = \cos\alpha\cos\beta - \sin\alpha\sin\beta$$

For a given frequency waveband $\omega_i$:
$$\begin{bmatrix} PE(\text{pos}+k, 2i) \\ PE(\text{pos}+k, 2i+1) \end{bmatrix} = \begin{bmatrix} \cos(\omega_i k) & \sin(\omega_i k) \\ -\sin(\omega_i k) & \cos(\omega_i k) \end{bmatrix} \begin{bmatrix} \sin(\omega_i \text{pos}) \\ \cos(\omega_i \text{pos}) \end{bmatrix}$$

This rotation matrix depends **only** on the relative distance $k$, not on the absolute position $\text{pos}$. Thus, a linear layer in the Transformer can learn to map absolute coordinates into relative distances.

#### 3. Dot-Product Decay (Symmetric Similarity)
The dot product between two positional encoding vectors $PE(\text{pos}_1) \cdot PE(\text{pos}_2)$ is symmetric and decays as the distance $|\text{pos}_1 - \text{pos}_2|$ increases. This means that, by default, tokens closer to each other in a sentence have higher positional similarity than tokens that are far apart.

---

## Supporting Pipeline & Components

To validate and test our positional encodings, the project contains a minimal pipeline that prepares text and combines embeddings with positional encodings:

```text
       English Corpus
             ↓
       Preprocessing
             ↓
         Token IDs
             ↓
      Word Embeddings
             ↓
    POSITIONAL ENCODING (Core)
             ↓
   Element-Wise Addition (X = E + PE)
             ↓
     Transformer Input
```

### 1. Preprocessing
The [Preprocessing](file:///home/sourav/Program/backup-sourav/programe/AI/transformer/positional-encoding/src/preprocessing/preprocessing.py) module splits sentences, builds a vocabulary mapping tokens to integer IDs, and manages the vocabulary size.
* **Corpus Size:** 3,001 sentences
* **Vocabulary Size:** 7,865 unique tokens

### 2. Word Embedding
The [Embedding](file:///home/sourav/Program/backup-sourav/programe/AI/transformer/positional-encoding/src/embeddings/word_embedding.py) module uses a trainable PyTorch embedding matrix of size `(vocab_size, d_model)`.
* **Embedding Dimension ($d_{\text{model}}$):** 512
* **Saves to:** [embeddings.pt](file:///home/sourav/Program/backup-sourav/programe/AI/transformer/positional-encoding/data/processed/embeddings.pt)

### 3. Positional Encoding
The [PositionalEncoding](file:///home/sourav/Program/backup-sourav/programe/AI/transformer/positional-encoding/src/positional_encoding/positional_encoding.py) class constructs the sinusoidal tensors of shape `(L, d_model)` dynamically for each sequence length $L$.
* **Saves to:** [positional_encodings.pt](file:///home/sourav/Program/backup-sourav/programe/AI/transformer/positional-encoding/data/processed/positional_encodings.pt)

### 4. Element-wise Addition
The [EmbeddingPositionalAddition](file:///home/sourav/Program/backup-sourav/programe/AI/transformer/positional-encoding/src/addition/addition.py) module computes the final combined representation:
$$X = E + PE$$
Where $E \in \mathbb{R}^{L \times 512}$ represents the word embeddings and $PE \in \mathbb{R}^{L \times 512}$ represents the positional encodings.
* **Saves to:** [transformer_inputs.pt](file:///home/sourav/Program/backup-sourav/programe/AI/transformer/positional-encoding/data/processed/transformer_inputs.pt)

---

## Variable Sequence Lengths

Rather than padding or truncating all inputs to a fixed global length, this repository maintains each sentence as an individual variable-length positional tensor:
* Sentence 1 $\to$ `(12, 512)`
* Sentence 2 $\to$ `(27, 512)`
* Sentence 3 $\to$ `(8, 512)`

This ensures the generated positional encodings exactly match the sequence lengths without introducing padding artifacts.

---

## Project Structure

```text
positional-encoding/
│
├── data/
│   ├── raw/
│   │   └── en_30k.txt
│   │
│   └── processed/
│       ├── embeddings.pt
│       ├── positional_encodings.pt
│       └── transformer_inputs.pt
│
├── playground/
│   ├── preprocessing.py
│   ├── embedding.py
│   ├── positional.py
│   └── transformer_input.py
│
└── src/
    ├── preprocessing/
    │   └── preprocessing.py
    │
    ├── embeddings/
    │   └── word_embedding.py
    │
    ├── positional_encoding/
    │   └── positional_encoding.py
    │
    └── addition/
        └── addition.py
```

---

## Setup & Execution

### 1. Requirements
* Python $\geq$ 3.12
* PyTorch
* CUDA (optional, automatically used if available)

### 2. Running Scripts
You can run the playground scripts to inspect the output at different pipeline stages:

```bash
# Verify preprocessing
python playground/preprocessing.py

# Verify embedding lookup
python playground/embedding.py

# Verify positional encoding values
python playground/positional.py

# Generate and save final inputs
python playground/transformer_input.py
```
