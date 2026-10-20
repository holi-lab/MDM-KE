"""Small helpers for the LLaDA denoising loop."""

import torch


def get_num_transfer_tokens(block_length: int, steps: int) -> torch.Tensor:
    """Number of tokens to commit at each step.

    Distributes ``block_length`` tokens evenly across ``steps``; earlier steps
    take any remainder.
    """
    if steps == 0:
        return torch.tensor([], dtype=torch.int64)
    base = block_length // steps
    remainder = block_length % steps
    schedule = torch.full((steps,), base, dtype=torch.int64)
    schedule[:remainder] += 1
    return schedule


def sample_tokens(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy top-1 token and its probability at every position (deterministic)."""
    orig_shape = logits.shape[:-1]
    vocab_size = logits.shape[-1]
    probs = torch.softmax(logits.reshape(-1, vocab_size), dim=-1)
    token = probs.argmax(dim=-1, keepdim=True)
    token_prob = torch.gather(probs, -1, token)
    return token.view(*orig_shape), token_prob.view(*orig_shape)
