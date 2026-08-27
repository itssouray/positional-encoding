import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.positional_encoding.positional_encoding import PositionalEncoding


seq_len = 10

pe = PositionalEncoding(seq_len)

print(pe.pe.shape)
print(pe.pe)