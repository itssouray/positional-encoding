import torch


class PositionalEncoding:
    def __init__(self, seq_len, d_model=512):
        self.seq_len = seq_len
        self.d_model = d_model
        self.pe = self._create_positional_encoding()


    def _create_positional_encoding(self):
        pe = torch.zeros(self.seq_len, self.d_model)

        # Position indices
        pos = torch.arange(self.seq_len).unsqueeze(1)

        # Even dimension indices
        i = torch.arange(0, self.d_model, 2)

        # Frequency denominator
        div_term = torch.pow(10000, i / self.d_model)

        # Angles
        angle = pos / div_term

        # Sine for even dimensions
        pe[:, 0::2] = torch.sin(angle)

        # Cosine for odd dimensions
        pe[:, 1::2] = torch.cos(angle)

        return pe