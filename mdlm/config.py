from dataclasses import dataclass


@dataclass
class EvalConfig:
    """Generation settings for LLaDA evaluation (see experiments/evaluate_mdlm.py)."""

    model_name_or_path: str = "GSAI-ML/LLaDA-8B-Instruct"
    mask_id: int = 126336
    eos_id: int = 126081
    use_cache: bool = False
    block_size: int = 32
    steps: int = 32
    max_gen: int = 32
