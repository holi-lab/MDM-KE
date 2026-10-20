"""MDLM-aware compute_z with partial-unmask AUGMENTATION.

Why
---
The original compute_z_mdm trains delta ONLY on the fully-masked state
`prompt + MASK × N`. At inference, MDM denoises progressively (one mask
unmasked per step), exposing the model to PARTIAL states such as
`prompt + tok_i + MASK × (N-1)`, `prompt + tok_i + tok_j + MASK × (N-2)`, …
which were never seen during compute_z training. For N=1 this is a no-op
(only one mask, one step). For N≥2 the delta optimized solely on the
all-masked state fails to generalize — empirically seen in our 2-tok+ runs.

This module trains delta over a MIXTURE of partial-unmask states. Each
gradient step:
  1. Picks k ∈ {0, 1, ..., N-1} (by default cycling through the values in order).
  2. Chooses k of the N target positions at random; replaces those mask
     tokens in the rewriting prompts with the corresponding target tokens
     and marks them -100 (no supervision).
  3. The remaining N-k positions keep their MASK and receive the standard
     target_id supervision.

The lookup_idxs (subject_last position where delta is injected), the kl_prompt
(single mask at the end), and the model forward / loss machinery are
identical to compute_z_mdm.

Notes
-----
- N=1 case is preserved: k can only be 0, so this reduces exactly to the
  original compute_z_mdm behaviour. Safe to use as drop-in.
- The same reveal positions are used across all rewriting samples in a
  single grad step (the target_ids are the same per request anyway).
- We always reveal CORRECT target tokens during training. At inference the
  revealed tokens may differ; modelling that mismatch would require a
  more complex curriculum, which we leave to future work.
- Loss normalisation is kept as `/ target_ids.size(0)` (= /N) to match the
  original compute_z_mdm loss magnitude and Adam dynamics; this means the
  effective gradient for the supervised positions scales by (N-k)/N, which
  Adam's moment estimates compensate.

Use via monkey-patch (wired through --use_aug_compute_z in evaluate_mdlm.py):
    import baselines.memit.memit_main as _mm
    from mdlm.compute_z_mdm_aug import compute_z as compute_z_aug
    _mm.compute_z = compute_z_aug
"""

import random
from typing import Dict, List

import numpy as np

# ─────────────────────────────────────────────────────────────────────
# Augmentation sampling strategy (settable by the CLI via set_aug_strategy).
# Default is "multi_k_sum" — k cycles through 0, 1, ..., N-1 in order, so every
# reveal count gets the same number of steps. "uniform" samples k ~ Uniform{0..N-1}.
# Other modes: "k0_weighted" (k=0 with prob _AUG_K0_WEIGHT, else uniform over
# {1..N-1}); "curriculum" (first half iters k=0, second half uniform {0..N-1}).
# ─────────────────────────────────────────────────────────────────────
_AUG_K_STRATEGY: str = "multi_k_sum"
_AUG_K0_WEIGHT: float = 0.5  # only used when _AUG_K_STRATEGY == "k0_weighted"
_POS_WEIGHT: tuple = ()       # per-target-position loss weight; empty = uniform 1.0
_REVEAL_POLICY: str = "random"  # "random" | "confidence" | "exclude_pos0"
_AUG_N_AWARE_RATIOS: tuple = ()  # per-k probabilities for n_aware (empty = hardcoded defaults). Must sum to 1.0.
_AUG_N_AWARE_RATIOS_LATE: tuple = ()  # if non-empty, _AUG_N_AWARE_RATIOS is used in first half iters and this in second half (time-varying schedule).


_VALID_STRATEGIES = (
    "uniform",
    "k0_weighted",
    "curriculum",
    "inverse_curriculum",
    "blockwise",
    "n_aware",
    "multi_k_sum",   # deterministic cycle: k = it % N (default)
    "gen_trace",     # sequential teacher forcing; each step's logit supervised at next unmask
    "adaptive",      # loss-aware: full sweep over all 2^N-1 states once, then pick argmax-loss
                     # state (stale entries refreshed); stop when ALL states < thresh. Handled
                     # in the main loop; _sample_k is bypassed.
)
_VALID_REVEAL_POLICIES = ("random", "confidence", "exclude_pos0", "sequential")


def set_aug_strategy(
    strategy: str,
    k0_weight: float = 0.5,
    pos_weight: tuple = (),
    reveal_policy: str = "random",
    n_aware_ratios: tuple = (),
    n_aware_ratios_late: tuple = (),
) -> None:
    """Set the augmentation knobs (called once from evaluate_mdlm.py).

    strategy: k-sampling distribution.
    pos_weight: per-target-position loss weight (empty tuple = uniform 1.0).
                If non-empty, length is at least max N expected; missing positions
                default to 1.0.
    reveal_policy: which positions to reveal for a given k.
      - "random": uniform random.sample (existing behavior)
      - "confidence": confidence-sorted (top-k by clean prob) — needs clean fwd
      - "exclude_pos0": never reveal pos 0 (always supervise it); when k = N
                       (no supervision left), falls back to revealing all incl. pos 0.
    """
    global _AUG_K_STRATEGY, _AUG_K0_WEIGHT, _POS_WEIGHT, _REVEAL_POLICY, _AUG_N_AWARE_RATIOS, _AUG_N_AWARE_RATIOS_LATE
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(
            f"Unknown aug strategy: {strategy!r} (choose one of {_VALID_STRATEGIES})"
        )
    if reveal_policy not in _VALID_REVEAL_POLICIES:
        raise ValueError(
            f"Unknown reveal_policy: {reveal_policy!r} (choose one of {_VALID_REVEAL_POLICIES})"
        )
    if n_aware_ratios:
        ratios = tuple(float(r) for r in n_aware_ratios)
        if abs(sum(ratios) - 1.0) > 1e-3:
            raise ValueError(f"n_aware_ratios must sum to 1.0, got {sum(ratios):.4f}: {ratios}")
        _AUG_N_AWARE_RATIOS = ratios
    else:
        _AUG_N_AWARE_RATIOS = ()
    if n_aware_ratios_late:
        ratios_late = tuple(float(r) for r in n_aware_ratios_late)
        if abs(sum(ratios_late) - 1.0) > 1e-3:
            raise ValueError(f"n_aware_ratios_late must sum to 1.0, got {sum(ratios_late):.4f}: {ratios_late}")
        if not n_aware_ratios:
            raise ValueError("n_aware_ratios_late requires n_aware_ratios (early segment) to also be set")
        _AUG_N_AWARE_RATIOS_LATE = ratios_late
    else:
        _AUG_N_AWARE_RATIOS_LATE = ()
    _AUG_K_STRATEGY = strategy
    _AUG_K0_WEIGHT = float(k0_weight)
    _POS_WEIGHT = tuple(float(w) for w in pos_weight) if pos_weight else ()
    _REVEAL_POLICY = reveal_policy


def _sample_k(it: int, N: int, total_iters: int) -> int:
    """Sample k ∈ {0..N-1} per iteration according to the configured strategy.

    Invariants:
      - N=1: returns 0 (no augmentation possible).
      - it=0: returns 0 (for target_init/kl_distr_init consistency with baseline).
    """
    if N <= 1 or it == 0:
        return 0
    if _AUG_K_STRATEGY == "uniform":
        return random.randint(0, N - 1)
    if _AUG_K_STRATEGY == "k0_weighted":
        # With prob _AUG_K0_WEIGHT: k=0; else uniform over {1..N-1}.
        if random.random() < _AUG_K0_WEIGHT:
            return 0
        return random.randint(1, N - 1)
    if _AUG_K_STRATEGY == "curriculum":
        # First half of iters: k=0 (lock baseline-like state); second half:
        # uniform over {0..N-1}.
        if it < total_iters // 2:
            return 0
        return random.randint(0, N - 1)
    if _AUG_K_STRATEGY == "inverse_curriculum":
        # First half: uniform 0..N-1; second half: k=0 (anchor at the end).
        if it < total_iters // 2:
            return random.randint(0, N - 1)
        return 0
    if _AUG_K_STRATEGY == "multi_k_sum":
        # Deterministic cycle: k = 0,1,...,N-1,0,1,...
        # Same total distribution as `uniform`, but deterministic — removes
        # sampling variance.
        return it % N
    if _AUG_K_STRATEGY == "gen_trace":
        # Handled in main loop's gen-trace path; the k value returned
        # here is unused, but we return 0 for safety.
        return 0
    if _AUG_K_STRATEGY == "blockwise":
        # 5 equal-size blocks. Plan: [k=0, k=0, k=1, k=1, k=N-1].
        block_size = max(1, total_iters // 5)
        block_idx = min(4, it // block_size)
        plan = [0, 0, 1, 1, N - 1]
        return min(N - 1, plan[block_idx])
    if _AUG_K_STRATEGY == "n_aware":
        # N-aware k distribution: more budget at low k (hard), less at high k (easy).
        # N=2: k=0 70%, k=1 30%   (== k0_weighted 0.7)
        # N=3: k=0 60%, k=1 30%, k=2 10%
        # N>=4: k=0 50%, k=1 25%, k=2 15%, k>=3 split remaining 10%
        r = random.random()
        # Override: explicit ratios per k (sum to 1.0). Last bucket spreads over k=len-1..N-1.
        # Time-varying: if _AUG_N_AWARE_RATIOS_LATE non-empty, switch to that schedule in second half iters.
        if _AUG_N_AWARE_RATIOS:
            active_ratios = _AUG_N_AWARE_RATIOS
            if _AUG_N_AWARE_RATIOS_LATE and it >= total_iters // 2:
                active_ratios = _AUG_N_AWARE_RATIOS_LATE
            cum = 0.0
            for i, p in enumerate(active_ratios):
                cum += p
                if r < cum:
                    if i == len(active_ratios) - 1 and N - 1 > i:
                        # Last bucket spreads remaining over k=i..N-1
                        return random.randint(i, N - 1)
                    return min(i, N - 1)
            return N - 1
        if N == 2:
            return 0 if r < 0.7 else 1
        if N == 3:
            return 0 if r < 0.6 else (1 if r < 0.9 else 2)
        # General N>=4
        thresholds = [0.50, 0.75, 0.90]
        for i, thr in enumerate(thresholds):
            if r < thr:
                return min(i, N - 1)
        # Remaining 10% spread over k=3..N-1
        return random.randint(3, N - 1)
    raise RuntimeError(f"Unhandled aug strategy: {_AUG_K_STRATEGY!r}")
import torch

from baselines.memit.compute_z import find_fact_lookup_idx
from baselines.memit.memit_hparams import MEMITHyperParams
from mdlm.compute_z_mdm import _resolve_mask_str, _build_mask_prefix, set_mask_layout  # noqa: F401 (re-export)
from util import nethook


def compute_z(
    model,
    tok,
    request: Dict,
    hparams: MEMITHyperParams,
    layer: int,
    context_templates: List,
) -> torch.Tensor:
    """Drop-in compute_z with partial-unmask augmentation."""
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

    # === Identical to compute_z_mdm: model params + target tokenization ===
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
    # All logit readouts below (confidence-based reveal, KL anchor, loss) must
    # apply the same shift, or the edit is fitted off-by-one. LLaDA is an
    # at-position MDM and must NOT be shifted. Same fix as compute_z_mdm.py.
    # Besides Dream, other shift-trained MDMs that set model.mdm_logit_shift
    # follow the same shift convention.
    is_dream = type(model).__name__ == "DreamModel" or getattr(
        model, "mdm_logit_shift", False
    )

    def _shift_seq(x):
        """Right-shift along the sequence dim: out[..., p, :] = x[..., p-1, :]."""
        return torch.cat([x[..., :1, :], x[..., :-1, :]], dim=-2)

    print(f"Computing right vector (v) [MDM + AUG]{' (dream logit shift ON)' if is_dream else ''}")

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
    N = int(len(target_ids))

    mask_token_str = _resolve_mask_str(tok)
    # Layout extra (n_plus_4 / model_prefix). Approximate prefix shared across
    # context templates to keep training cost modest.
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
    all_prompts = rewriting_prompts + kl_prompts

    input_tok = tok(
        [prompt.format(request["subject"]) for prompt in all_prompts],
        return_tensors="pt",
        padding=True,
    ).to("cuda")

    # === Base (fully-masked) rewriting targets — last N positions ===
    rewriting_targets_base = torch.tensor(-100, device="cuda").repeat(
        len(rewriting_prompts), *input_tok["input_ids"].shape[1:]
    )
    for i in range(len(rewriting_prompts)):
        ex_len = input_tok["attention_mask"][i].sum()
        rewriting_targets_base[i, ex_len - N : ex_len] = target_ids

    # Base input_ids (fully-masked); we clone+modify per iteration.
    input_ids_base = input_tok["input_ids"].clone()

    # Precompute ex_len per rewriting sample (for fast reveal-position calc).
    n_rew = len(rewriting_prompts)
    ex_lens = [int(input_tok["attention_mask"][i].sum().item()) for i in range(n_rew)]

    # === lookup_idxs: identical to compute_z_mdm ===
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

    loss_layer = max(hparams.v_loss_layer, layer)
    print(f"Rewrite layer is {layer}")
    print(f"Tying optimization objective to {loss_layer}")
    print(f"Target token count N={N}; aug picks k ∈ {{0..{N-1}}} per step (strategy: {_AUG_K_STRATEGY})")

    # === delta optimisation setup (identical) ===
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
            # Handles both tuple (Dream/LLaDA) and plain tensor (4.57
            # LlamaDecoderLayer) outputs. Same handling as compute_z_mdm.py.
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

    # === Confidence-aware reveal: measure clean model's prob at each target position
    # ONCE per fact (no delta), then reveal positions sorted by confidence.
    confidence_order = None  # list of position indices in confidence-desc order
    if _REVEAL_POLICY == "confidence" and N > 1:
        with torch.no_grad():
            clean_out = model(
                input_ids=input_ids_base[:1],
                attention_mask=input_tok["attention_mask"][:1],
            )
        clean_logits = clean_out.logits[0]  # (L, V)
        if is_dream:
            clean_logits = _shift_seq(clean_logits)
        ex_len_0 = ex_lens[0]
        probs_at_target = []
        for rel_idx in range(N):
            abs_pos = ex_len_0 - N + rel_idx
            p_dist = torch.softmax(clean_logits[abs_pos].float(), dim=-1)
            probs_at_target.append(float(p_dist[target_ids[rel_idx]].item()))
        confidence_order = sorted(range(N), key=lambda i: -probs_at_target[i])
        print(
            f"[confidence_aware] target probs (pos→prob): "
            f"{ {i: round(probs_at_target[i], 6) for i in range(N)} }  "
            f"order={confidence_order}"
        )

    # === Per-position loss weight tensor (broadcast on rewriting samples).
    # Default: uniform 1.0. If _POS_WEIGHT provided, apply per target position.
    if _POS_WEIGHT and N > 0:
        pw = list(_POS_WEIGHT[:N]) + [1.0] * max(0, N - len(_POS_WEIGHT))
        pos_weight_per_target = torch.tensor(pw[:N], device="cuda")
        print(f"[pos_weight] applying per-position loss weight: {pw[:N]}")
    else:
        pos_weight_per_target = None

    n_aug_steps_by_k = {k: 0 for k in range(max(N, 1))}

    # === adaptive strategy: loss-aware state selection + all-state early stop ===
    # State = sorted tuple of revealed positions. Phase 1 sweeps all 2^N-1 states
    # once in k-ascending order ((), (0,), (1,), ... — it=0 is () = k=0, preserving
    # the target_init/kl_distr_init invariant). Afterwards each step picks the
    # highest-loss unconverged state; entries older than _STALE steps are
    # re-measured first (shared delta can un-converge a previously passed state).
    # Terminates when every state's loss is < ADAPT_THRESH and fresh.
    adaptive = _AUG_K_STRATEGY == "adaptive" and N > 1
    ADAPT_THRESH = 5e-2  # same scale as baseline compute_z_mdm early-stop (k=0 metric identical)
    if adaptive:
        from itertools import combinations as _combos
        _all_states = [c for _kk in range(N) for c in _combos(range(N), _kk)]
        if len(_all_states) > 63:
            print(f"[adaptive] {len(_all_states)} states > 63 — falling back to multi_k_sum schedule")
            adaptive = False
        else:
            adapt_loss = {s: None for s in _all_states}
            adapt_last_it = {s: -1 for s in _all_states}
            _STALE = 2 * len(_all_states)
            print(f"[adaptive] {len(_all_states)} states, thresh={ADAPT_THRESH}, stale_window={_STALE}")

    def _adaptive_pick(it):
        for s in _all_states:  # phase 1: unmeasured states, k-ascending
            if adapt_loss[s] is None:
                return s
        oldest = min(_all_states, key=lambda s: adapt_last_it[s])
        if it - adapt_last_it[oldest] > _STALE:
            return oldest
        pending = [s for s in _all_states if adapt_loss[s] >= ADAPT_THRESH]
        if pending:
            return max(pending, key=lambda s: adapt_loss[s])
        return oldest  # all converged — keep refreshing until the termination check passes

    for it in range(hparams.v_num_grad_steps):
        # === AUGMENTATION: sample partial-unmask state for this grad step ===
        # First iter is forced k=0 (target_init / kl_distr_init reference). All
        # subsequent k samples follow `_AUG_K_STRATEGY` (uniform / k0_weighted /
        # curriculum), set externally via set_aug_strategy().
        if adaptive:
            cur_state = _adaptive_pick(it)
            k = len(cur_state)
        else:
            cur_state = None
            k = _sample_k(it, N, hparams.v_num_grad_steps)
        n_aug_steps_by_k[k] += 1

        cur_input_ids = input_ids_base.clone()
        cur_targets = rewriting_targets_base.clone()

        if k > 0:
            # Same k reveal positions for all rewriting samples (target_ids identical per request).
            if adaptive:
                # State chosen by loss, not by reveal policy.
                reveal_positions_in_target = list(cur_state)
            elif _REVEAL_POLICY == "confidence" and confidence_order is not None:
                # Top-k by clean confidence (mimics inference's confidence-based commit).
                reveal_positions_in_target = list(confidence_order[:k])
            elif _REVEAL_POLICY == "exclude_pos0":
                # Never reveal pos 0 (always supervised). If k == N, no supervised
                # positions left — fall back to revealing all to keep loss well-defined.
                candidates = list(range(1, N))
                if k >= N or k > len(candidates):
                    reveal_positions_in_target = list(range(N))
                else:
                    reveal_positions_in_target = random.sample(candidates, k)
            elif _REVEAL_POLICY == "sequential":
                # Reveal first k positions (left-to-right teacher forcing).
                # Mimics generation order; combined with multi_k_sum k-schedule
                # yields a curriculum: k=0 (all mask) → k=1 (1st revealed) → k=2 → ...
                reveal_positions_in_target = list(range(k))
            else:  # "random" (default)
                reveal_positions_in_target = random.sample(range(N), k)
            for i in range(n_rew):
                ex_len = ex_lens[i]
                for rel_idx in reveal_positions_in_target:
                    abs_pos = ex_len - N + rel_idx
                    cur_input_ids[i, abs_pos] = target_ids[rel_idx]
                    cur_targets[i, abs_pos] = -100  # don't supervise revealed positions
        # === / AUGMENTATION ===

        # Build modified input_tok (only input_ids changed; attention_mask unchanged because
        # we replaced mask-tokens with target-tokens at the same positions, keeping length).
        cur_input_tok = {
            "input_ids": cur_input_ids,
            "attention_mask": input_tok["attention_mask"],
        }
        rewriting_targets = cur_targets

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
            logits = model(**cur_input_tok).logits
            if is_dream:
                logits = _shift_seq(logits)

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
        full_repr = output[: n_rew]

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

        # If per-position weight is set, build a weight tensor matching `loss` shape.
        # Each target position abs_pos = ex_lens[i] - N + rel_idx → weight pos_weight_per_target[rel_idx].
        if pos_weight_per_target is not None:
            pw_tensor = torch.ones_like(loss)
            for i in range(n_rew):
                ex_len_i = ex_lens[i]
                for rel_idx in range(N):
                    pw_tensor[i, ex_len_i - N + rel_idx] = pos_weight_per_target[rel_idx]
            effective_mask = mask.to(loss.device) * pw_tensor
        else:
            effective_mask = mask.to(loss.device)

        # Normalisation kept as / N (= target_ids.size(0)) to match original compute_z_mdm
        # loss magnitude. The effective gradient for the (N-k) supervised positions scales
        # by (N-k)/N, which Adam's moment estimates absorb across iterations.
        nll_loss_each = -(loss * effective_mask).sum(1) / target_ids.size(0)
        nll_loss = nll_loss_each.mean()
        kl_loss = hparams.kl_factor * torch.nn.functional.kl_div(
            kl_distr_init, kl_log_probs, log_target=True, reduction="batchmean"
        )
        weight_decay = hparams.v_weight_decay * (
            torch.norm(delta) / torch.norm(target_init) ** 2
        )
        from mdlm.compute_z_mdm import _compute_penalty_loss, _LOSS_PENALTY_LAMBDA as _PEN_L
        penalty_loss = _compute_penalty_loss(log_probs, mask, N)
        loss = nll_loss + kl_loss.to(nll_loss.device) + weight_decay.to(nll_loss.device) + _PEN_L * penalty_loss.to(nll_loss.device)

        # For the printed avg-prob we use the # of supervised positions (N-k), not N,
        # so the per-position metric stays interpretable across iterations with different k.
        # nll_loss_each[i] = -(sum_supervised log P_i) / N  →  avg log P over supervised:
        n_supervised = max(N - k, 1)
        avg_log_p_per_supervised = -nll_loss_each * target_ids.size(0) / n_supervised
        avg_prob_supervised = torch.exp(avg_log_p_per_supervised).mean().item()
        print(
            f"[k={k}/{N-1}] loss {np.round(loss.item(), 3)} = {np.round(nll_loss.item(), 3)} "
            f"+ {np.round(kl_loss.item(), 3)} + {np.round(weight_decay.item(), 3)} "
            f"avg prob of [{request['target_new']['str']}] "
            f"(over {n_supervised} masked positions) = {avg_prob_supervised}"
        )

        # NOTE: NO early-stop in aug. The baseline compute_z_mdm breaks on
        # `loss < 5e-2`, which is safe under its single-state training. In aug
        # the loss at high-k iterations (e.g. k=N-1, 1 mask left) can drop to
        # ~0 because predicting 1 token given N-1 revealed targets is trivial.
        # Early-stopping there would leave delta optimised only on that easy
        # state, ignoring k=0/k=1/… states that the inference denoising
        # actually visits. We always run the full v_num_grad_steps budget.
        # EXCEPTION — "adaptive": stopping requires ALL states below threshold
        # simultaneously (fresh within the stale window), so the single-easy-state
        # failure mode above cannot trigger it.

        if adaptive:
            # Per-position NLL so the threshold is comparable across k (base's
            # nll at k=0 is already a per-position average over N positions).
            _per_pos_nll = float(
                (nll_loss_each * target_ids.size(0) / max(N - k, 1)).mean()
            )
            state_metric = (
                _per_pos_nll
                + float(kl_loss)
                + float(weight_decay)
                + float(_PEN_L * penalty_loss)
            )
            adapt_loss[cur_state] = state_metric
            adapt_last_it[cur_state] = it
            if (
                all(v is not None for v in adapt_loss.values())
                and all(v < ADAPT_THRESH for v in adapt_loss.values())
                and all(it - adapt_last_it[s] <= _STALE for s in _all_states)
            ):
                print(
                    f"[adaptive] all {len(_all_states)} states < {ADAPT_THRESH} "
                    f"within stale window — stopping at it={it + 1}/{hparams.v_num_grad_steps}"
                )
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
    print(f"AUG step distribution (k -> #steps): {dict(n_aug_steps_by_k)}")

    return target
