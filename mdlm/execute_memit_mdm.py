"""MDLM-aware execute_memit: cur_zs is computed on `prompt + MASK × N` instead
of `raw prompt`, so the residual targets = zs - cur_zs operates around the
same context as compute_z_mdm's target_init.

Why
---
In AR, the subject_last hidden at layer L is identical between "prompt + target"
and "prompt only" (causal attention can't see future tokens), so
compute_z's `target_init` ≈ execute_memit's `cur_zs` → `targets ≈ delta` and
`clamp_norm_factor` directly bounds the residual.

In MDM (LLaDA, bidirectional attention) the mask token at the end of the
sequence influences every other position's hidden state. The mask-augmented
prompt used inside compute_z_mdm and the raw prompt used inside the original
execute_memit produce *different* layer-L hidden states for the same subject —
typically by ~250 units of L2 norm. The bulk of `targets` then becomes this
context-mismatch baseline rather than the actual delta we optimised, and
`clamp` is effectively absorbed.

This file is a near-verbatim copy of baselines/memit/memit_main.py:execute_memit;
the only change is the `context_templates` argument passed into
`get_module_input_output_at_words`, which now appends N mask tokens per request
(N = len(tok(request["target_new"]["str"]))). Everything else, including the
closed-form solver and shape handling, is untouched.

Use via monkey-patch (already wired in experiments/evaluate_mdlm.py under
--use_mdm_compute_z):
    import baselines.memit.memit_main as _mm
    from mdlm.execute_memit_mdm import execute_memit as execute_memit_mdm
    _mm.execute_memit = execute_memit_mdm
"""

import os
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines.memit.compute_z import get_module_input_output_at_words
from mdlm.compute_ks_mdm import compute_ks_mdm
from baselines.memit.memit_hparams import MEMITHyperParams
from baselines.memit.memit_main import (
    get_context_templates,
    get_cov,
    upd_matrix_match_shape,
)
from mdlm.compute_z_mdm import _resolve_mask_str, compute_z
from util import nethook


# === AlphaEdit-MDM (AlphaEdit† in the paper) ===
# Setting env MDLM_ALPHAEDIT_P_DIR to a folder with P_L{layer}_thr0.02.pt files
# (produced by scripts/compute_nullspace_P.py) replaces MEMIT's cov-adjusted
# solve with AlphaEdit's null-space-projected solve (mirrors the AlphaEdit
# update; cache_c=0 because there is a single batch).
# env MDLM_ALPHAEDIT_L2 sets the L2 term (default 10, the usual AlphaEdit value).
# All MDM machinery (compute_z(_aug), ks, cur_zs, ...) is shared, so the Dream
# logit shift is inherited automatically.
_ALPHAEDIT_P_CACHE: dict = {}


def _get_alphaedit_P(p_dir: str, layer: int) -> torch.Tensor:
    key = (p_dir, layer)
    if key not in _ALPHAEDIT_P_CACHE:
        path = os.path.join(p_dir, f"P_L{layer}_thr0.02.pt")
        _ALPHAEDIT_P_CACHE[key] = torch.load(path, map_location="cpu").double()
        print(f"[AlphaEdit] loaded P: {path}")
    return _ALPHAEDIT_P_CACHE[key]


def execute_memit(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: MEMITHyperParams,
    cache_template: Optional[str] = None,
) -> Dict[str, Tuple[torch.Tensor]]:
    """MDM-aware drop-in replacement for baselines.memit.memit_main.execute_memit."""

    # ─────────────────────────────────────────────────────────────────────
    # [MDM patch] temporarily switch padding_side (left → right)
    # ─────────────────────────────────────────────────────────────────────
    # LLaDA1Backend forces tokenizer.padding_side='left' to align the prompts in a
    # batch during unmasking generation (in the LLaDA backend init code).
    # MEMIT's compute_ks / get_module_input_output_at_words, however, assume
    # **right padding**: the last token position of the subject word (= the fact
    # lookup position) is computed in the coordinates of the *original*,
    # left-aligned prompt.
    # Batched calls under left padding shift positions to the right by the padding
    # amount, so the hidden state is read at a wrong token (or another sample's
    # token). With N=10 batched calls, the cur_zs norm of some samples was observed
    # to blow up from ~540 to ~2400 (checked against single-sample, one-by-one calls).
    # → Force right padding only during the MEMIT call; restore the original value on exit.
    _orig_padding_side = tok.padding_side
    tok.padding_side = "right"
    try:
        return _execute_memit_inner(model, tok, requests, hparams, cache_template)
    finally:
        tok.padding_side = _orig_padding_side


def _execute_memit_inner(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: MEMITHyperParams,
    cache_template: Optional[str] = None,
) -> Dict[str, Tuple[torch.Tensor]]:
    """Body of execute_memit; wrapped by padding_side context above."""

    deltas = {}

    requests = deepcopy(requests)
    for i, request in enumerate(requests):
        if request["target_new"]["str"][0] != " ":
            requests[i]["target_new"]["str"] = " " + request["target_new"]["str"]
    for request in requests[:10]:
        print(
            f"MEMIT request sample: "
            f"[{request['prompt'].format(request['subject'])}] -> [{request['target_new']['str']}]"
        )

    weights = {
        f"{hparams.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
            model, f"{hparams.rewrite_module_tmp.format(layer)}.weight"
        )
        for layer in hparams.layers
    }
    weights_copy = {k: v.detach().clone() for k, v in weights.items()}

    context_templates = get_context_templates(model, tok)
    z_layer = hparams.layers[-1]
    z_list = []

    for request in requests:
        cache_fname = (
            Path(
                str(cache_template).format(
                    z_layer, hparams.clamp_norm_factor, request["case_id"]
                )
            )
            if cache_template is not None
            else None
        )
        data_loaded = False
        if cache_fname is not None and cache_fname.exists():
            try:
                data = np.load(cache_fname)
                z_list.append(torch.from_numpy(data["v_star"]).to("cuda"))
                data_loaded = True
            except Exception as e:
                print(f"Error reading cache file due to {e}. Recomputing...")

        if not data_loaded:
            cur_z = compute_z(
                model,
                tok,
                request,
                hparams,
                z_layer,
                context_templates,
            )

            z_list.append(cur_z)

            if cache_fname is not None:
                cache_fname.parent.mkdir(exist_ok=True, parents=True)
                np.savez(
                    cache_fname,
                    **{"v_star": cur_z.detach().cpu().numpy()},
                )
                print(f"Cached k/v pair at {cache_fname}")

    zs = torch.stack(z_list, dim=1)

    # === MDM: precompute per-request mask suffix (N_i = target token count) ===
    # tokenize each request's target_new with the leading space already
    # prepended above (line 80-82) — matches what compute_z_mdm tokenizes.
    mask_token_str = _resolve_mask_str(tok)  # "<|mask|>" for Dream, "<|mdm_mask|>" for LLaDA

    def _n_target_tokens(s_: str) -> int:
        # Same target_ids cleanup as compute_z_mdm: length after dropping a leading
        # BOS/UNK and a SentencePiece phantom-space token ('▁' alone). A mismatch
        # inflates the mask count, so the first mask gets supervised with a space.
        ids = tok(s_, return_tensors="pt").input_ids[0].tolist()
        if ids and ids[0] in (tok.bos_token_id, tok.unk_token_id):
            ids = ids[1:]
        if len(ids) > 1 and tok.decode([ids[0]]).strip() == "":
            ids = ids[1:]
        return len(ids)

    n_mask_per_req = [_n_target_tokens(req["target_new"]["str"]) for req in requests]
    masked_prompt_templates = [
        req["prompt"] + (mask_token_str * n_mask_per_req[i])
        for i, req in enumerate(requests)
    ]

    for i, layer in enumerate(hparams.layers):
        print(f"\n\nLAYER {layer}\n")

        # === MDM CHANGE ===
        # Use mask-augmented contexts so the key-extraction lookup position
        # aligns with cur_zs (which is also computed on prompt+mask inputs).
        # Critical for fact_token='last': otherwise the key falls on the last
        # prompt token while cur_zs falls on the last mask — different
        # positions, association collapses (LLaDA efficacy: 0.046 → fixed).
        # Harmless for fact_token='subject_*' (subject sits before masks).
        layer_ks = compute_ks_mdm(
            model, tok, requests, hparams, layer, context_templates, n_mask_per_req
        ).T
        # === / MDM CHANGE ===
        print(f"Writing {layer_ks.size(1)} key/value pair(s) into layer {layer}")

        # === MDM CHANGE ===
        # Use mask-augmented prompts so cur_zs is measured under the same
        # input distribution as compute_z_mdm's target_init.
        cur_zs = get_module_input_output_at_words(
            model,
            tok,
            z_layer,
            context_templates=masked_prompt_templates,
            words=[request["subject"] for request in requests],
            module_template=hparams.layer_module_tmp,
            fact_token_strategy=hparams.fact_token,
        )[1].T
        # === / MDM CHANGE ===

        targets = zs - cur_zs
        print("z error", torch.linalg.norm(targets, dim=0).mean())

        repeat_factor = (layer_ks.size(1) // targets.size(1))
        targets = targets.repeat_interleave(repeat_factor, dim=1)

        force_recompute = False
        cov = get_cov(
            model,
            tok,
            hparams.rewrite_module_tmp.format(layer),
            hparams.mom2_dataset,
            hparams.mom2_n_samples if not force_recompute else hparams.mom2_n_samples // 10,
            hparams.mom2_dtype,
            force_recompute=force_recompute,
        )

        layer_ks, targets = layer_ks.double(), targets.double()

        resid = targets / (len(hparams.layers) - i)

        # SUIT-style relative outlier clamp on per-column residuals
        # (columns = facts × context templates). Diagnosis stats always
        # printed; clamping is opt-in via env MDLM_RESID_CLAMP_RATIO (e.g. 5.0).
        resid_norms = torch.linalg.norm(resid, dim=0)
        if resid_norms.numel() > 1:
            _med = resid_norms.median()
            print(
                f"[ResidStats] L{layer}: median {_med.item():.3f} "
                f"max {resid_norms.max().item():.3f} "
                f">5x-med {(resid_norms > 5.0 * _med).sum().item()}/{resid_norms.numel()}"
            )
            _ratio = float(os.environ.get("MDLM_RESID_CLAMP_RATIO", "0") or 0)
            if _ratio > 0:
                _thr = _med * _ratio
                _mask = resid_norms > _thr
                if _mask.any():
                    _scale = torch.ones_like(resid_norms)
                    _scale[_mask] = _med / (resid_norms[_mask] + 1e-8)
                    resid = resid * _scale.unsqueeze(0)
                    print(
                        f"[ResidClamp] L{layer}: {_mask.sum().item()} col(s) "
                        f"clamped to median (thr {_thr.item():.3f})"
                    )
        _alphaedit_p_dir = os.environ.get("MDLM_ALPHAEDIT_P_DIR", "")
        if _alphaedit_p_dir:
            # AlphaEdit projected solve (cache_c=0: single batch)
            _P = _get_alphaedit_P(_alphaedit_p_dir, layer).to(layer_ks.device)
            _L2 = float(os.environ.get("MDLM_ALPHAEDIT_L2", "10"))
            upd_matrix = torch.linalg.solve(
                _P @ (layer_ks @ layer_ks.T)
                + _L2 * torch.eye(layer_ks.shape[0], dtype=torch.float64, device=layer_ks.device),
                _P @ layer_ks @ resid.T,
            )
            print(f"[AlphaEdit] L{layer}: projected solve (L2={_L2})")
            _delta_pair = (
                upd_matrix.detach().float().cpu(),
                torch.eye(resid.shape[0], dtype=torch.float32),
            )
        else:
            adj_k = torch.linalg.solve(
                hparams.mom2_update_weight * cov.double() + layer_ks @ layer_ks.T,
                layer_ks,
            )
            upd_matrix = resid @ adj_k.T
            _delta_pair = (adj_k.detach().cpu(), resid.detach().cpu())

        weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
        upd_matrix = upd_matrix_match_shape(upd_matrix, weights[weight_name].shape)

        print("orig norm", torch.linalg.norm(weights[weight_name]))
        print("upd norm", torch.linalg.norm(upd_matrix))

        with torch.no_grad():
            weights[weight_name][...] = weights_copy[weight_name] + upd_matrix.float()
            deltas[weight_name] = _delta_pair

        cov.cpu()
        for x in [layer_ks, cur_zs, targets]:
            x.cpu()
            del x
        torch.cuda.empty_cache()

    # Restore state of original model — apply_memit_to_model re-applies via
    # `deltas`, mirroring upstream behaviour.
    with torch.no_grad():
        for k, v in weights.items():
            v[...] = weights_copy[k]

    print(f"Deltas successfully computed for {list(weights.keys())}")

    return deltas
