"""Minimal LLaDA backend used by the editing evaluation.

LLaDA attends bidirectionally over the whole canvas (prompt + all mask
positions), so every denoising step is a plain full-sequence forward pass.
No KV cache is used: knowledge editing modifies MLP weights, and the
evaluation always re-runs the full forward on the edited model.

The block interface (plan / prepare / forward / finalize) is kept so that the
generation loop in ``experiments/evaluate_mdlm.py`` reads the same way for
single-block (target-length) and multi-block generation.
"""

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# LLaDA-8B special token ids / sizes.
MASK_ID = 126336
EOS_ID = 126081
EOT_ID = 126348
D_H = 4096  # hidden size


@dataclass(frozen=True)
class GenerationPlan:
    """Sequence allocation and block iteration order for one generation."""

    total_length: int
    num_blocks: int
    block_indices: tuple[int, ...]


@dataclass
class GenerationState:
    total_length: int = 0
    prompt_length: int = 0


@dataclass
class BlockState:
    block_start: int = 0
    current_window_end: int = 0


@dataclass
class ForwardOutput:
    logits: torch.Tensor  # (1, block_length, vocab_size)
    hidden_states: torch.Tensor  # (1, block_length, d_h), last layer


class LLaDA1Backend:
    """LLaDA-8B wrapper: model/tokenizer loading + block-wise full forwards."""

    def __init__(self, model_name_or_path: str, use_cache: bool = False):
        if use_cache:
            raise NotImplementedError(
                "KV-cache generation is not supported; editing evaluation runs "
                "LLaDA with full-sequence forwards (use_cache=False)."
            )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()
        self.use_cache = False
        # Generation-side convention. The editing code (mdlm/compute_z_mdm*.py,
        # mdlm/execute_memit_mdm.py) temporarily switches to right padding.
        self.tokenizer.padding_side = "left"
        self.mask_id = MASK_ID
        self.eos_id = EOS_ID
        self.eot_id = EOT_ID
        self.d_h = D_H

    def plan_generation(self, prompt_length: int, gen_length: int, block_length: int) -> GenerationPlan:
        if gen_length % block_length != 0:
            raise ValueError(
                f"gen_length must be divisible by block_length, got "
                f"gen_length={gen_length}, block_length={block_length}."
            )
        num_blocks = gen_length // block_length
        return GenerationPlan(
            total_length=prompt_length + gen_length,
            num_blocks=num_blocks,
            block_indices=tuple(range(num_blocks)),
        )

    def prepare_generation(self, x: torch.Tensor, num_blocks: int, block_length: int, prompt_length: int) -> GenerationState:
        return GenerationState(total_length=x.shape[1], prompt_length=prompt_length)

    def prepare_block(self, x: torch.Tensor, block_idx: int, block_length: int, gen_state: GenerationState) -> BlockState:
        block_start = gen_state.prompt_length + block_idx * block_length
        return BlockState(block_start=block_start, current_window_end=block_start + block_length)

    def forward_block_step(
        self,
        x: torch.Tensor,
        block_idx: int,
        block_length: int,
        block_state: BlockState,
        gen_state: GenerationState,
    ) -> ForwardOutput:
        """Full-sequence bidirectional forward; returns the active block's slice."""
        outputs = self.model(
            input_ids=x[:, : gen_state.total_length],
            output_hidden_states=True,
            use_cache=False,
        )
        s, e = block_state.block_start, block_state.current_window_end
        return ForwardOutput(
            logits=outputs.logits[:, s:e, :],
            hidden_states=outputs.hidden_states[-1][:, s:e, :],
        )

    def finalize_block(self, x, block_idx, block_length, block_state, gen_state) -> None:
        return None
