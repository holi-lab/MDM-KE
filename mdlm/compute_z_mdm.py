"""MDLM-aware compute_z for MEMIT-style editors on LLaDA.

This is a minimal patch of baselines/memit/compute_z.py: every line is
identical except the rewriting prompt construction, where the target prefix
string is replaced with len(target_ids) consecutive MASK tokens.

Why
---
The original AR compute_z feeds `prompt + target` (target tokens unmasked)
and supervises the last N positions' logits, leveraging the autoregressive
"position i's logit predicts position i+1's token" convention.

LLaDA is a masked diffusion model: at evaluation it sees `prompt + [MASK]`
and the mask position's logit is the distribution at that very position.
When we train compute_z on the AR-style input (no mask), the learned delta
moves logits on the "all-unmasked" forward path, but the LLaDA generation
forward path takes `prompt + mask` and the delta's effect there is not
guaranteed to align.

Replacing the target prefix with mask tokens aligns the training input
distribution with the inference (generation) distribution. The supervision
indices and the rest of the optimisation loop are unchanged: in AR they
land on `prompt_last + target_prefix` positions; in MDM they land on the
mask positions — both spell "the last N positions of the input".

Use via monkey-patch:
    import baselines.memit.memit_main as _mm
    from mdlm.compute_z_mdm import compute_z as compute_z_mdm
    _mm.compute_z = compute_z_mdm
"""

from typing import Dict, List

import numpy as np
import torch

from baselines.memit.compute_z import find_fact_lookup_idx
from baselines.memit.memit_hparams import MEMITHyperParams
from util import nethook

# Module-level mask layout setting (set by CLI via set_mask_layout).
# - "default": exactly N mask tokens (matches LLaDA inference budget).
# - "n_plus_4": N + buffer mask tokens (matches Dream inference w/ +4 budget).
# - "model_prefix": pre-generate the first `buffer` tokens with the (pre-edit)
#   model, prepend their decoded string, then N mask tokens. Approximates the
#   actual inference context (article/glue tokens fill the buffer slots).
_MASK_LAYOUT: str = "default"
_LAYOUT_BUFFER: int = 4

# Loss penalty (α): down-weight prob of "sentence-ending" tokens at target
# positions during v* learning. Empirically Dream's mask-filling prior puts
# high mass on EOS/punct/stopwords even at content positions, blocking v*
# from pushing the true target token. Penalty pushes those down.
_LOSS_PENALTY_LAMBDA: float = 0.0
_LOSS_PENALTY_TOKENS: tuple = ()


def set_mask_layout(layout: str, buffer: int = 4) -> None:
    assert layout in ("default", "n_plus_4", "model_prefix"), f"unknown layout {layout!r}"
    global _MASK_LAYOUT, _LAYOUT_BUFFER
    _MASK_LAYOUT = layout
    _LAYOUT_BUFFER = int(buffer)


def set_loss_penalty(lambda_: float, tokens: tuple) -> None:
    global _LOSS_PENALTY_LAMBDA, _LOSS_PENALTY_TOKENS
    _LOSS_PENALTY_LAMBDA = float(lambda_)
    _LOSS_PENALTY_TOKENS = tuple(int(t) for t in tokens)


def _compute_penalty_loss(log_probs: "torch.Tensor", mask: "torch.Tensor", N: int) -> "torch.Tensor":
    """Sum of P(ending token) at target positions, averaged per-sample.

    log_probs: (B, S, V)   mask: (B, S)   N: target tokens per sample
    Returns scalar tensor.
    """
    if _LOSS_PENALTY_LAMBDA <= 0 or not _LOSS_PENALTY_TOKENS:
        return torch.tensor(0.0, device=log_probs.device)
    pen_ids = torch.tensor(_LOSS_PENALTY_TOKENS, device=log_probs.device)
    end_log_probs = log_probs.index_select(-1, pen_ids)        # (B, S, |P|)
    end_probs_sum = end_log_probs.exp().sum(-1)                # (B, S)
    masked = end_probs_sum * mask.to(end_probs_sum.device)     # only target pos
    # Average over (samples × target positions per sample = N)
    return masked.sum() / (log_probs.shape[0] * max(1, N))


def _build_mask_prefix(model, tok, sample_prompt: str, mask_token_str: str, N: int):
    assert layout in ("default", "n_plus_4", "model_prefix"), f"unknown layout {layout!r}"
    global _MASK_LAYOUT, _LAYOUT_BUFFER
    _MASK_LAYOUT = layout
    _LAYOUT_BUFFER = int(buffer)


def _build_mask_prefix(model, tok, sample_prompt: str, mask_token_str: str, N: int):
    """Return (extra_str, decoded_prefix_log) for the mask layout in use."""
    if _MASK_LAYOUT == "default":
        return ""
    if _MASK_LAYOUT == "n_plus_4":
        return mask_token_str * _LAYOUT_BUFFER
    if _MASK_LAYOUT == "model_prefix":
        if not hasattr(model, "diffusion_generate"):
            # Fallback for non-Dream backends.
            return mask_token_str * _LAYOUT_BUFFER
        prompt_ids = tok(sample_prompt, return_tensors="pt").input_ids.to("cuda")
        with torch.no_grad():
            full_gen = model.diffusion_generate(
                prompt_ids,
                max_new_tokens=N + _LAYOUT_BUFFER,
                block_length=N + _LAYOUT_BUFFER,
                steps=N + _LAYOUT_BUFFER + 1,
                temperature=0.0, top_p=None, top_k=None,
                alg="maskgit_plus", alg_temp=0.0,
            )
        prefix_ids = full_gen[0, prompt_ids.shape[1] : prompt_ids.shape[1] + _LAYOUT_BUFFER]
        prefix_str = tok.decode(prefix_ids, skip_special_tokens=True)
        print(f"[compute_z] model_prefix layout: prefix={prefix_str!r}")
        return prefix_str
    raise RuntimeError(f"unhandled layout {_MASK_LAYOUT!r}")


def _resolve_mask_str(tok) -> str:
    """Return the model-specific MDM mask token string.

    - Dream: tokenizer declares `mask_token = "<|mask|>"` (id 151666).
    - LLaDA-1.0: tokenizer does NOT declare mask_token (returns None), but the
      project convention `"<|mdm_mask|>"` round-trips to the dedicated MASK_ID
      (126336, verified at backend init).
    """
    if getattr(tok, "mask_token", None) is not None:
        return tok.mask_token
    return "<|mdm_mask|>"


def compute_z(
    model,
    tok,
    request: Dict,
    hparams: MEMITHyperParams,
    layer: int,
    context_templates: List,
) -> torch.Tensor:
    """MDLM-aware drop-in replacement for baselines.memit.compute_z.

    Signature and return value match the AR version exactly so it can be
    monkey-patched in without touching execute_memit.
    """

    # ─────────────────────────────────────────────────────────────────────
    # [MDM patch] temporarily switch padding_side (left → right)
    # ─────────────────────────────────────────────────────────────────────
    # LLaDA1Backend sets tokenizer.padding_side='left' for generation. Inside
    # compute_z, however, several prompts (rewriting × context_templates + kl)
    # are tokenized as one batch with padding=True, and supervision is placed on
    # the last N positions of each sample via
    # rewriting_targets[i, ex_len - N : ex_len] = target_ids.
    # With left padding the front of the sequence is filled with pads, so the
    # absolute coordinates (ex_len - N : ex_len) no longer point at the mask
    # slots. The subject_last index returned by find_fact_lookup_idx would also
    # have to be shifted by the padding, but it is not. As a result, samples whose
    # prompt length differs within the batch are trained/measured at wrong positions.
    # → Force right padding only while compute_z runs; restore on exit.
    _orig_padding_side = tok.padding_side
    tok.padding_side = "right"
    try:
        return _compute_z_inner(model, tok, request, hparams, layer, context_templates)
    finally:
        tok.padding_side = _orig_padding_side


def _compute_z_inner(
    model,
    tok,
    request: Dict,
    hparams: MEMITHyperParams,
    layer: int,
    context_templates: List,
) -> torch.Tensor:
    """Body of compute_z; wrapped by padding_side context above."""

    # Get model parameters
    lm_w, ln_f = (
        nethook.get_module(model, f"{hparams.lm_head_module}").weight.T,
        nethook.get_module(model, hparams.ln_f_module),
    )
    try:
        lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
    except LookupError:
        lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)

    # Dream (LLaMA-arch) predicts position p from logits[p-1]; its generation
    # path compensates with a right shift (mdlm/dream/generation_utils_block.py:462).
    # Mask-position supervision must read the same shifted distributions, or the
    # edit is fitted off-by-one (the target lands one slot late — outputs like
    # " Lup Lupus"). LLaDA is an at-position MDM and must NOT be shifted.
    # Besides Dream, other shift-trained MDMs that set model.mdm_logit_shift
    # follow the same shift convention.
    is_dream = type(model).__name__ == "DreamModel" or getattr(
        model, "mdm_logit_shift", False
    )

    def _shift_seq(x):
        """Right-shift along the sequence dim: out[:, p] = x[:, p-1]."""
        return torch.cat([x[:, :1], x[:, :-1]], dim=1)

    print(f"Computing right vector (v) [MDM]{' (dream logit shift ON)' if is_dream else ''}")

    # Tokenize target into list of int token IDs (already has leading space
    # prepended by execute_memit; see baselines/memit/memit_main.py:80).
    target_ids = tok(request["target_new"]["str"], return_tensors="pt").to("cuda")[
        "input_ids"
    ][0]
    if target_ids[0] == tok.bos_token_id or target_ids[0] == tok.unk_token_id:
        target_ids = target_ids[1:]
    # SentencePiece tokenizers split " X" into ['▁', '▁X', ...], so a phantom space
    # token becomes the first target and the first mask is supervised with '▁'
    # (this collapses efficacy). Drop a whitespace-only leading token (no-op for BPE).
    if len(target_ids) > 1 and tok.decode([int(target_ids[0])]).strip() == "":
        target_ids = target_ids[1:]

    # === MDM-aware input construction ===
    # 1) rewriting prompts: replace target prefix string with N mask tokens.
    # 2) kl prompts: also end with a single mask token. AR uses "{} is a" and
    #    reads next-token logit at subject_last; in MDM the "next-token"
    #    convention is gone, so the anchor is the mask position itself.
    mask_token_str = _resolve_mask_str(tok)  # "<|mask|>" for Dream, "<|mdm_mask|>" for LLaDA
    N = len(target_ids)
    # Layout extra (n_plus_4 / model_prefix). Use first rewriting prompt as the
    # representative for model_prefix generation; the same prefix is shared
    # across context templates (cheap, approximate).
    sample_prompt = (
        context_templates[0][0].format(request["prompt"]).format(request["subject"])
    )
    extra_str = _build_mask_prefix(model, tok, sample_prompt, mask_token_str, N)
    mask_str = extra_str + mask_token_str * N
    rewriting_prompts = [
        context.format(request["prompt"]) + mask_str
        for context_types in context_templates
        for context in context_types
    ]
    kl_prompts = ["{} is a" + mask_token_str]
    # === / MDM-aware ===

    all_prompts = rewriting_prompts + kl_prompts

    input_tok = tok(
        [prompt.format(request["subject"]) for prompt in all_prompts],
        return_tensors="pt",
        padding=True,
    ).to("cuda")

    # Compute rewriting targets. Same supervision shape as AR: last N
    # positions of each rewriting prompt receive target_ids. In MDM those
    # positions are the mask slots.
    rewriting_targets = torch.tensor(-100, device="cuda").repeat(
        len(rewriting_prompts), *input_tok["input_ids"].shape[1:]
    )
    for i in range(len(rewriting_prompts)):
        ex_len = input_tok["attention_mask"][i].sum()
        rewriting_targets[i, ex_len - len(target_ids) : ex_len] = target_ids

    # Compute indices of the subject token (delta injection site).
    # With fact_token='last', index -1 points at padding, so compute each sample's
    # last non-pad position directly from attention_mask. In an MDM that slot is
    # the last mask token of the input, i.e. the position of the fact's last token.
    if hparams.fact_token == "last":
        lookup_idxs = [
            input_tok["attention_mask"][i].sum().item() - 1
            for i in range(len(all_prompts))
        ]
        i0_idx = lookup_idxs[0]
        sentence = all_prompts[0].format(request["subject"])
        print(
            f"Lookup index found: {i0_idx} | Sentence: {sentence} | Token:",
            tok.decode(tok(sentence)["input_ids"][i0_idx]),
        )
    else:
        lookup_idxs = [
            find_fact_lookup_idx(
                prompt, request["subject"], tok, hparams.fact_token, verbose=(i == 0)
            )
            for i, prompt in enumerate(all_prompts)
        ]

    # Finalize rewrite and loss layers
    loss_layer = max(hparams.v_loss_layer, layer)
    print(f"Rewrite layer is {layer}")
    print(f"Tying optimization objective to {loss_layer}")

    # Set up the latent delta to optimise.
    if hasattr(model.config, "n_embd"):
        delta = torch.zeros((model.config.n_embd,), requires_grad=True, device="cuda")
    elif hasattr(model.config, "hidden_size"):
        delta = torch.zeros((model.config.hidden_size,), requires_grad=True, device="cuda")
    else:
        raise NotImplementedError
    target_init, kl_distr_init = None, None

    def edit_output_fn(cur_out, cur_layer):
        nonlocal target_init

        if cur_layer == hparams.layer_module_tmp.format(layer):
            # The layer module output may be a tuple (vendored Dream, LLaDA) or a
            # plain tensor (LlamaDecoderLayer in transformers 4.57). The edit is
            # in-place, so returning cur_out as-is works either way.
            h = cur_out[0] if isinstance(cur_out, tuple) else cur_out
            if target_init is None:
                print("Recording initial value of v*")
                target_init = h[0, lookup_idxs[0]].detach().clone()

            for i, idx in enumerate(lookup_idxs):
                if len(lookup_idxs) != len(h):
                    h[idx, i, :] += delta
                else:
                    h[i, idx, :] += delta

        return cur_out

    opt = torch.optim.Adam([delta], lr=hparams.v_lr)
    nethook.set_requires_grad(False, model)

    for it in range(hparams.v_num_grad_steps):
        opt.zero_grad()

        with nethook.TraceDict(
            module=model,
            layers=[
                hparams.layer_module_tmp.format(loss_layer),
                hparams.layer_module_tmp.format(layer),
            ],
            retain_input=False,
            retain_output=True,
            edit_output=edit_output_fn,
        ) as tr:
            logits = model(**input_tok).logits
            if is_dream:
                logits = _shift_seq(logits)

            # KL anchor: read the mask-position logit at each kl prompt's end
            # (in MDM, the anchor's "what follows the subject context" sense
            # lives at the mask slot, not at subject_last with AR next-token).
            n_rew = len(rewriting_prompts)
            kl_logits = torch.stack(
                [
                    logits[
                        n_rew + i,
                        input_tok["attention_mask"][n_rew + i].sum().item() - 1,
                        :,
                    ]
                    for i in range(len(kl_prompts))
                ],
                dim=0,
            )
            kl_log_probs = torch.nn.functional.log_softmax(kl_logits, dim=1)
            if kl_distr_init is None:
                kl_distr_init = kl_log_probs.detach().clone()

        _tr_out = tr[hparams.layer_module_tmp.format(loss_layer)].output
        # Handles both tuple (Dream/LLaDA) and plain tensor (4.57 LlamaDecoderLayer) outputs
        output = _tr_out[0] if isinstance(_tr_out, tuple) else _tr_out
        if output.shape[1] != rewriting_targets.shape[1]:
            output = torch.transpose(output, 0, 1)
        full_repr = output[: len(rewriting_prompts)]

        log_probs = torch.log_softmax(
            ln_f(full_repr) @ lm_w.to(full_repr.device) + lm_b.to(full_repr.device),
            dim=2,
        )
        if is_dream:
            log_probs = _shift_seq(log_probs)
        loss = torch.gather(
            log_probs,
            2,
            torch.where(rewriting_targets != -100, rewriting_targets, 0)
            .unsqueeze(2)
            .to(log_probs.device),
        ).squeeze(2)
        mask = (rewriting_targets != -100).float()

        nll_loss_each = -(loss * mask.to(loss.device)).sum(1) / target_ids.size(0)
        nll_loss = nll_loss_each.mean()
        kl_loss = hparams.kl_factor * torch.nn.functional.kl_div(
            kl_distr_init, kl_log_probs, log_target=True, reduction="batchmean"
        )
        weight_decay = hparams.v_weight_decay * (
            torch.norm(delta) / torch.norm(target_init) ** 2
        )
        penalty_loss = _compute_penalty_loss(log_probs, mask, len(target_ids))
        loss = nll_loss + kl_loss.to(nll_loss.device) + weight_decay.to(nll_loss.device) + _LOSS_PENALTY_LAMBDA * penalty_loss.to(nll_loss.device)
        print(
            f"loss {np.round(loss.item(), 3)} = {np.round(nll_loss.item(), 3)} "
            f"+ {np.round(kl_loss.item(), 3)} + {np.round(weight_decay.item(), 3)} "
            f"+ pen={np.round((_LOSS_PENALTY_LAMBDA * penalty_loss.item()), 3)} "
            f"avg prob of [{request['target_new']['str']}] "
            f"{torch.exp(-nll_loss_each).mean().item()}"
        )
        if loss < 5e-2:
            break

        if it == hparams.v_num_grad_steps - 1:
            break

        loss.backward()
        opt.step()

        max_norm = hparams.clamp_norm_factor * target_init.norm()
        if delta.norm() > max_norm:
            with torch.no_grad():
                delta[...] = delta * max_norm / delta.norm()

    target = target_init + delta
    print(
        f"Init norm {target_init.norm()} | Delta norm {delta.norm()} | Target norm {target.norm()}"
    )

    return target
