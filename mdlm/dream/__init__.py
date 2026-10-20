"""Vendored Dream MDLM model code.

Origin: HKUNLP / Dream-org's Dream-v0 modeling code, mirrored from
`Learning-to-Parallel-Decoding/dream/model/` at 2026-05-22.

Why vendor: lets us patch model internals (e.g. for nethook tracing, MEMIT
edits) without depending on `trust_remote_code=True` downloading code from
the HF Hub. Weights are still loaded from the HF Hub via
`DreamModel.from_pretrained("Dream-org/Dream-v0-Instruct-7B", ...)`.

Mask token: id=151666, string="<|mask|>" (verified via tokenizer).
"""

from .configuration_dream import DreamConfig
from .modeling_dream import DreamModel, DreamBaseModel
from .tokenization_dream import DreamTokenizer

# Constants for MDM-aware MEMIT integration (parallels mdlm/backends/llada1.py).
MASK_ID = 151666
MASK_STR = "<|mask|>"
EOS_ID = 151643  # <|endoftext|>
PAD_ID = 151643
BOS_ID = 151665  # <|beginoftext|>
D_H = 3584       # Dream-7B hidden size (verified at smoke test)
N_LAYERS = 28    # Dream-v0-Instruct-7B num_hidden_layers (verified)

__all__ = [
    "DreamConfig",
    "DreamModel",
    "DreamBaseModel",
    "DreamTokenizer",
    "MASK_ID",
    "MASK_STR",
    "EOS_ID",
    "PAD_ID",
    "BOS_ID",
    "D_H",
]
