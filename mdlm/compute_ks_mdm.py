"""MDM-aware compute_ks: mask-augments context templates so the key
extraction position aligns with cur_zs (which is also measured on
mask-augmented inputs in `execute_memit_mdm`).

Why this exists
---------------
`baselines.memit.compute_ks` builds key contexts as
`context.format(request["prompt"])` — no mask suffix. But the matching
`cur_zs` measurement in `execute_memit_mdm` runs on
`prompt + [MASK] × N`. For `fact_token='subject_*'` this asymmetry is
harmless (the subject sits before the appended masks, so the lookup
position is identical in both inputs and only the bidirectional
context that influences the hidden state differs slightly). For
`fact_token='last'` the asymmetry is fatal: the key falls on the last
prompt token (e.g. " is") while cur_zs falls on the last mask — two
different token positions. MEMIT then learns an association across
mismatched positions and editing collapses (observed: LLaDA
fact_token='last' efficacy = 0.046 vs subject_last = 0.908 on the
same N=500 set).

This module mirrors `compute_ks` with one change: each
`context.format(prompt)` is suffixed with `mask × N_i` (per-request
target token count), matching exactly what `cur_zs` and
`compute_z_mdm` see.
"""

from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines.memit.compute_z import get_module_input_output_at_words
from baselines.memit.memit_hparams import MEMITHyperParams

from .compute_z_mdm import _resolve_mask_str


def compute_ks_mdm(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: MEMITHyperParams,
    layer: int,
    context_templates: List[List[str]],
    n_mask_per_req: List[int],
) -> torch.Tensor:
    """Mirrors `baselines.memit.compute_ks` with mask augmentation.

    Args:
      n_mask_per_req: number of mask tokens to append for each request
        (= length of that request's tokenized ``target_new`` string,
        as computed in execute_memit_mdm).

    Returns: tensor of shape (n_requests, d_model) — same as compute_ks.
    """
    mask_token_str = _resolve_mask_str(tok)

    layer_ks = get_module_input_output_at_words(
        model,
        tok,
        layer,
        context_templates=[
            context.format(request["prompt"]) + (mask_token_str * n_mask_per_req[ri])
            for ri, request in enumerate(requests)
            for context_type in context_templates
            for context in context_type
        ],
        words=[
            request["subject"]
            for request in requests
            for context_type in context_templates
            for _ in context_type
        ],
        module_template=hparams.rewrite_module_tmp,
        fact_token_strategy=hparams.fact_token,
    )[0]

    context_type_lens = [0] + [len(context_type) for context_type in context_templates]
    context_len = sum(context_type_lens)
    context_type_csum = np.cumsum(context_type_lens).tolist()

    ans = []
    for i in range(0, layer_ks.size(0), context_len):
        tmp = []
        for j in range(len(context_type_csum) - 1):
            start, end = context_type_csum[j], context_type_csum[j + 1]
            tmp.append(layer_ks[i + start : i + end].mean(0))
        ans.append(torch.stack(tmp, 0).mean(0))
    return torch.stack(ans, dim=0)
