"""Causal Tracing entry point for MDM models (LLaDA-8B, Dream-v0).

Implements two forward semantics:
  - mode="single"     — AR-style single forward over [prompt + MASK*gen_length].
                        Target position = first mask (== prompt_len). Closest
                        to the original ROME spec.
  - mode="trajectory" — Run clean denoising end-to-end first, identify the
                        (step s*, position p*) where the answer token commits,
                        then re-run that step with corruption + patching.
                        MDM-native semantics.

Shared primitives (trace_with_patch, plot_trace_heatmap, etc.) live in
experiments/causal_trace_common.py.

The MDMTracer class exposes the same interface (.model, .tokenizer,
.num_layers, .layername(num, kind)) as ModelAndTokenizer in causal_trace.py so
the common patching loop is reused.
"""

import argparse
import json
import os

import numpy
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from dsets import KnownsDataset
from experiments.causal_trace_common import (
    _normalize_token_ranges,
    collect_embedding_std,
    decode_tokens,
    find_token_range,
    load_facts,
    parse_noise_rule,
    predict_from_input,
    trace_important_states,
    trace_important_window,
    trace_with_patch,
)
from util import nethook
from util.globals import DATA_DIR


# MDM mask token ids (hard-coded per known architecture).
MDM_MASK_IDS = {
    "llada1": 126336,
    "dream": 151666,
}


def mdm_layername(arch, num, kind=None):
    """Module names for hook injection on MDM architectures.

    The paths follow the module structure of the LLaDA remote code
    (modeling_llada.py) and of mdlm/dream/modeling_dream.py.
    """
    if arch == "llada1":
        # LLaDA-8B-Instruct (config: block_type="llama", block_group_size=1)
        if kind == "embed":
            return "model.transformer.wte"
        if kind == "attn":
            return f"model.transformer.blocks.{num}.attn_out"
        if kind == "mlp":
            return f"model.transformer.blocks.{num}.ff_out"
        return f"model.transformer.blocks.{num}"
    if arch == "dream":
        # Dream-v0-Instruct-7B (standard LLaMA-style module paths)
        if kind == "embed":
            return "model.embed_tokens"
        if kind == "attn":
            return f"model.layers.{num}.self_attn"
        if kind == "mlp":
            return f"model.layers.{num}.mlp"
        return f"model.layers.{num}"
    raise ValueError(f"Unknown MDM arch: {arch!r}")


class MDMTracer:
    """Wrap an MDM HF model for causal tracing.

    Exposes the interface expected by causal_trace_common (.model, .tokenizer,
    .num_layers, .layername). Forces use_cache=False so embed-level hooks
    propagate correctly (the prefix-KV-cache path would freeze the prompt
    embeddings).
    """

    def __init__(self, model_name, model_arch, torch_dtype=torch.bfloat16):
        if model_arch not in MDM_MASK_IDS:
            raise ValueError(
                f"Unknown model_arch {model_arch!r}; expected one of {list(MDM_MASK_IDS)}"
            )
        self.model_arch = model_arch
        self.mask_id = MDM_MASK_IDS[model_arch]
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer.padding_side = "right"
        if model_arch == "dream":
            # Dream's HF config auto_map only lists AutoModel (no AutoModelForCausalLM).
            # Use the vendored DreamModel class directly (same as experiments/evaluate_dream.py).
            from mdlm.dream import DreamModel
            self.model = DreamModel.from_pretrained(model_name, torch_dtype=torch_dtype)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, trust_remote_code=True, torch_dtype=torch_dtype
            )
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False
        nethook.set_requires_grad(False, self.model)
        self.model.eval().cuda()
        if model_arch == "dream":
            # Dream is LLaMA-arch: raw logits[p] predict position p+1. Its
            # generation path compensates with a right-shift
            # (generation_utils_block.py:462). Causal tracing reads logits at
            # answer_pos directly, so apply the same shift here or the readout
            # is off-by-one (yields filler/EOS instead of the answer). LLaDA is
            # at-position MDM and must NOT be shifted.
            _orig_forward = self.model.forward

            def _shifted_forward(*args, **kwargs):
                out = _orig_forward(*args, **kwargs)
                lg = out.logits
                out.logits = torch.cat([lg[:, :1], lg[:, :-1]], dim=1)
                return out

            self.model.forward = _shifted_forward
        self.num_layers = self._detect_num_layers()
        # Sanity: confirm the expected block module path exists.
        expected = self.layername(0)
        names = {n for n, _ in self.model.named_modules()}
        if expected not in names:
            raise RuntimeError(
                f"Module path {expected!r} not found in model. Inspect with "
                f"`for n,_ in model.named_modules(): print(n)` and update "
                f"mdm_layername()."
            )

    def _detect_num_layers(self):
        cfg = self.model.config
        if hasattr(cfg, "n_layers"):
            return cfg.n_layers
        if hasattr(cfg, "num_hidden_layers"):
            return cfg.num_hidden_layers
        raise RuntimeError("Cannot detect num_layers from model.config")

    def layername(self, num, kind=None):
        return mdm_layername(self.model_arch, num, kind)

    def __repr__(self):
        return (
            f"MDMTracer(arch={self.model_arch}, layers={self.num_layers}, "
            f"mask_id={self.mask_id}, model={type(self.model).__name__})"
        )


def make_inputs_mdm(tokenizer, prompts, mask_id, gen_length, device="cuda"):
    """Tokenize prompts and append `gen_length` MASK tokens to each.

    Returns:
        inp: dict with input_ids (B, L) and attention_mask (B, L).
        prompt_lens: list[int], length of each prompt (where masks begin).

    All prompts in the batch must be the same string (replicated for samples),
    so prompt_lens are all equal — we return a single int.
    """
    assert all(p == prompts[0] for p in prompts), (
        "MDM single-shot expects replicated prompts (same string for all batch rows)."
    )
    prompt_ids = tokenizer.encode(prompts[0])
    prompt_len = len(prompt_ids)
    full = prompt_ids + [mask_id] * gen_length
    input_ids = torch.tensor([full] * len(prompts), device=device)
    attention_mask = torch.ones_like(input_ids)
    return dict(input_ids=input_ids, attention_mask=attention_mask), prompt_len


def expand_to_restated(
    input_ids_row, subject_token_ids, prompt_len, prompt_subject_range
):
    """Find subject-token occurrences in the generation area and combine with
    the prompt subject range into a list of (b, e) ranges for multi-range
    corruption.

    For MDM `--corrupt_restated`: even though the model has not committed any
    real tokens yet at the start of single-shot mode, this matters for
    trajectory mode where x at step s* may already contain restated subject
    tokens.

    Args:
        input_ids_row: 1D tensor of token ids for one sequence.
        subject_token_ids: list of int, subject's token ids.
        prompt_len: int, position where generation area starts.
        prompt_subject_range: (b, e) prompt subject range.
    """
    L = input_ids_row.shape[0]
    subj_set = set(int(t) for t in subject_token_ids)
    extra = []
    for i in range(prompt_len, L):
        if int(input_ids_row[i].item()) in subj_set:
            extra.append((i, i + 1))
    return [prompt_subject_range] + extra


def calculate_hidden_flow_mdm_single(
    tracer,
    prompt,
    subject,
    samples=10,
    noise=0.1,
    gen_length=8,
    token_range=None,
    uniform_noise=False,
    replace=False,
    window=10,
    kind=None,
    expect=None,
    corrupt_restated=False,
):
    """MDM single-shot causal tracing.

    Equivalent to causal_trace_common.calculate_hidden_flow but:
      - Appends gen_length MASK tokens to the prompt.
      - Predicts the answer at position prompt_len (first mask), not -1.
      - Optionally extends corruption to subject tokens that appear in the
        generation area (for AR-style single-shot this is a no-op since the
        generation area is all MASK; the flag matters in trajectory mode).
    """
    inp, prompt_len = make_inputs_mdm(
        tracer.tokenizer, [prompt] * (samples + 1), tracer.mask_id, gen_length
    )
    answer_pos = prompt_len  # first mask position
    with torch.no_grad():
        answer_t, base_score = [
            d[0] for d in predict_from_input(tracer.model, inp, answer_pos=answer_pos)
        ]
    [answer] = decode_tokens(tracer.tokenizer, [answer_t])
    if expect is not None and answer.strip() != expect:
        return dict(correct_prediction=False)

    e_range = find_token_range(tracer.tokenizer, inp["input_ids"][0], subject)
    if token_range == "subject_last":
        token_range = [e_range[1] - 1]
    elif token_range is not None:
        raise ValueError(f"Unknown token_range: {token_range}")

    tokens_to_mix = e_range
    if corrupt_restated:
        subject_token_ids = tracer.tokenizer.encode(subject, add_special_tokens=False)
        tokens_to_mix = expand_to_restated(
            inp["input_ids"][0], subject_token_ids, prompt_len, e_range
        )

    embed_ln = tracer.layername(0, "embed")
    low_score = trace_with_patch(
        tracer.model, inp, [], answer_t, tokens_to_mix,
        embed_layername=embed_ln,
        noise=noise, uniform_noise=uniform_noise,
        answer_pos=answer_pos,
    ).item()
    if not kind:
        differences = trace_important_states(
            tracer.model, tracer.num_layers, inp, tokens_to_mix, answer_t,
            layername_fn=tracer.layername,
            embed_layername=embed_ln,
            noise=noise, uniform_noise=uniform_noise, replace=replace,
            token_range=token_range,
            answer_pos=answer_pos,
        )
    else:
        differences = trace_important_window(
            tracer.model, tracer.num_layers, inp, tokens_to_mix, answer_t,
            layername_fn=tracer.layername,
            embed_layername=embed_ln,
            noise=noise, uniform_noise=uniform_noise, replace=replace,
            window=window, kind=kind, token_range=token_range,
            answer_pos=answer_pos,
        )
    differences = differences.detach().cpu()
    return dict(
        scores=differences,
        low_score=low_score,
        high_score=base_score,
        input_ids=inp["input_ids"][0],
        input_tokens=decode_tokens(tracer.tokenizer, inp["input_ids"][0]),
        subject_range=e_range,
        answer=answer,
        window=window,
        correct_prediction=True,
        kind=kind or "",
        prompt_len=prompt_len,
        gen_length=gen_length,
    )


def denoise_record_trajectory(
    tracer,
    prompt_ids,
    gen_length,
    block_length=8,
    num_steps_per_block=None,
):
    """Run clean denoising step-by-step, recording hidden states each step.

    Greedy unmasking: each step picks the masked position(s) inside the current
    block with the highest top-1 confidence and commits the argmax token.

    Returns:
        trajectory: list[dict] in chronological order. Each entry contains:
          - step (int), block_idx (int)
          - x_before (Tensor[1, L]) — sequence before this step's commits
          - hidden_states (list[Tensor[1, L, d_h]]) — embed output + per-block
            output (length == num_layers + 1)
          - commits: list of (pos, token_id, confidence)
        x_final (Tensor[1, L]) — sequence after all blocks denoised
    """
    device = "cuda"
    mask_id = tracer.mask_id
    model = tracer.model
    prompt_len = len(prompt_ids)
    L = prompt_len + gen_length
    num_blocks = (gen_length + block_length - 1) // block_length
    if num_steps_per_block is None:
        num_steps_per_block = block_length

    layer_names = [tracer.layername(0, "embed")] + [
        tracer.layername(ell) for ell in range(tracer.num_layers)
    ]

    x = torch.tensor([prompt_ids + [mask_id] * gen_length], device=device)
    trajectory = []
    step_counter = 0

    for block_idx in range(num_blocks):
        block_start = prompt_len + block_idx * block_length
        block_end = min(block_start + block_length, L)
        block_mask_count = block_end - block_start
        per_step = max(1, block_mask_count // num_steps_per_block)

        for _sub in range(num_steps_per_block):
            mask_positions = [
                p for p in range(block_start, block_end) if x[0, p].item() == mask_id
            ]
            if not mask_positions:
                break

            with torch.no_grad(), nethook.TraceDict(model, layer_names) as td:
                out = model(input_ids=x, use_cache=False)
            logits = out.logits  # (1, L, V)

            hidden_states = []
            for ln in layer_names:
                h = td[ln].output
                if isinstance(h, tuple):
                    h = h[0]
                hidden_states.append(h.detach().cpu())

            x_before = x.detach().cpu().clone()

            probs = torch.softmax(logits.float(), dim=-1)
            scored = []
            for p in mask_positions:
                top_p, top_id = torch.max(probs[0, p], dim=-1)
                scored.append((p, float(top_p.item()), int(top_id.item())))
            scored.sort(key=lambda c: -c[1])

            n_commit = min(per_step, len(scored))
            commits = []
            for p, conf, tok_id in scored[:n_commit]:
                x[0, p] = tok_id
                commits.append((p, tok_id, conf))

            trajectory.append(
                dict(
                    step=step_counter,
                    block_idx=block_idx,
                    x_before=x_before,
                    hidden_states=hidden_states,
                    commits=commits,
                )
            )
            step_counter += 1

    return trajectory, x.detach().cpu()


def find_target_commit(trajectory, target_token_id):
    """Earliest (step, position) where target_token_id is committed."""
    for entry in trajectory:
        for (p, tok_id, _conf) in entry["commits"]:
            if tok_id == target_token_id:
                return entry["step"], p
    return None, None


def find_target_commit_any(trajectory, candidate_ids):
    """Earliest (step, position, matched_id) where any id in `candidate_ids`
    is committed. Returns (None, None, None) if no match."""
    cand = set(candidate_ids)
    for entry in trajectory:
        for (p, tok_id, _conf) in entry["commits"]:
            if tok_id in cand:
                return entry["step"], p, tok_id
    return None, None, None


def calculate_hidden_flow_mdm_trajectory(
    tracer,
    prompt,
    subject,
    target_token,
    samples=10,
    noise=0.1,
    gen_length=16,
    block_length=8,
    num_steps_per_block=None,
    token_range=None,
    uniform_noise=False,
    replace=False,
    window=10,
    kind=None,
    corrupt_restated=False,
):
    """MDM trajectory-anchored causal tracing.

    Stage A — Clean denoising end-to-end:
        Step-by-step generation, record per-step hidden_states + commits.
        Find (s*, p*) = the (step, position) where `target_token` first commits.

    Stage B — Corrupted baseline + patched runs at step s*:
        Reconstruct x_at_s* from the trajectory snapshot. Run the standard
        ROME `trace_with_patch` over this single step's forward — clean row 0,
        corrupted rows 1+, patch one (layer, position) at a time. Read out
        P(target_token at p*) for each patch.

    Result keys match the AR path's `calculate_hidden_flow` plus s_star /
    p_star / target_token_id for trajectory bookkeeping.
    """
    device = "cuda"
    prompt_ids = tracer.tokenizer.encode(prompt)
    prompt_len = len(prompt_ids)

    # Tokenizers split "Antarctica" and " Antarctica" into different ids; the
    # answer in the generation area is the leading-space variant. Try both.
    candidate_ids = set()
    for variant in (target_token, " " + target_token):
        ids = tracer.tokenizer.encode(variant, add_special_tokens=False)
        if ids:
            candidate_ids.add(ids[0])
    if not candidate_ids:
        return dict(correct_prediction=False)

    trajectory, _x_final = denoise_record_trajectory(
        tracer, prompt_ids, gen_length, block_length, num_steps_per_block
    )
    s_star, p_star, target_token_id = find_target_commit_any(trajectory, candidate_ids)
    if s_star is None:
        return dict(correct_prediction=False)

    target_entry = trajectory[s_star]
    x_at_s = target_entry["x_before"].to(device)

    # Replicate to batch (clean + N corrupted).
    batch_ids = x_at_s.repeat(samples + 1, 1)
    inp = dict(
        input_ids=batch_ids,
        attention_mask=torch.ones_like(batch_ids),
    )

    # Clean P(target) at p* from a fresh single-row forward (matches the
    # trajectory's actual commit probability).
    with torch.no_grad():
        out_clean = tracer.model(input_ids=x_at_s, use_cache=False)
    clean_probs = torch.softmax(out_clean.logits[0, p_star].float(), dim=-1)
    p_clean = float(clean_probs[target_token_id].item())

    e_range = find_token_range(tracer.tokenizer, x_at_s[0], subject)

    tokens_to_mix = e_range
    if corrupt_restated:
        subject_token_ids = tracer.tokenizer.encode(subject, add_special_tokens=False)
        tokens_to_mix = expand_to_restated(
            x_at_s[0], subject_token_ids, prompt_len, e_range
        )

    if token_range == "subject_last":
        token_range = [e_range[1] - 1]
    elif token_range is not None:
        raise ValueError(f"Unknown token_range: {token_range}")

    embed_ln = tracer.layername(0, "embed")
    low_score = trace_with_patch(
        tracer.model, inp, [], target_token_id, tokens_to_mix,
        embed_layername=embed_ln,
        noise=noise, uniform_noise=uniform_noise,
        answer_pos=p_star,
    ).item()

    if not kind:
        differences = trace_important_states(
            tracer.model, tracer.num_layers, inp, tokens_to_mix, target_token_id,
            layername_fn=tracer.layername,
            embed_layername=embed_ln,
            noise=noise, uniform_noise=uniform_noise, replace=replace,
            token_range=token_range,
            answer_pos=p_star,
        )
    else:
        differences = trace_important_window(
            tracer.model, tracer.num_layers, inp, tokens_to_mix, target_token_id,
            layername_fn=tracer.layername,
            embed_layername=embed_ln,
            noise=noise, uniform_noise=uniform_noise, replace=replace,
            window=window, kind=kind, token_range=token_range,
            answer_pos=p_star,
        )
    differences = differences.detach().cpu()
    return dict(
        scores=differences,
        low_score=low_score,
        high_score=p_clean,
        input_ids=x_at_s[0],
        input_tokens=decode_tokens(tracer.tokenizer, x_at_s[0]),
        subject_range=e_range,
        answer=target_token,
        window=window,
        correct_prediction=True,
        kind=kind or "",
        prompt_len=prompt_len,
        gen_length=gen_length,
        s_star=s_star,
        p_star=p_star,
        target_token_id=target_token_id,
    )


def main():
    parser = argparse.ArgumentParser(description="Causal Tracing — MDM models")

    def aa(*args, **kwargs):
        parser.add_argument(*args, **kwargs)

    aa(
        "--model_name",
        required=True,
        help="HF model id (e.g. GSAI-ML/LLaDA-8B-Instruct or Dream-org/Dream-v0-Instruct-7B)",
    )
    aa(
        "--model_arch",
        required=True,
        choices=list(MDM_MASK_IDS),
        help="MDM architecture family for module path resolution",
    )
    aa("--mode", default="single", choices=["single", "trajectory"])
    aa("--fact_file", default=None)
    aa("--output_dir", default="results/CausalTrace/{model_name}")
    aa("--noise_level", default="s3", type=parse_noise_rule)
    aa("--replace", default=0, type=int)
    aa("--samples", default=10, type=int)
    aa("--gen_length", default=8, type=int,
       help="Number of MASK tokens appended after prompt. For single-shot mode 8 is plenty; for trajectory mode use a realistic length (default trajectory: 16).")
    aa("--block_length", default=8, type=int,
       help="Trajectory mode only: denoising block size.")
    aa("--num_steps_per_block", default=None, type=int,
       help="Trajectory mode only: number of denoising sub-steps per block (default = block_length, i.e. one token per step).")
    aa("--corrupt_restated", action="store_true",
       help="Also corrupt subject tokens that appear in the generation area.")
    aa("--limit", default=None, type=int,
       help="Process only the first N facts (sanity testing).")
    aa("--num_shards", default=1, type=int,
       help="Split the dataset across N processes (modulo sharding). σ is still "
            "computed over the FULL dataset in every shard, so results are "
            "identical to an unsharded run.")
    aa("--shard_id", default=0, type=int,
       help="This process's shard index in [0, num_shards). Processes facts "
            "where fact_idx %% num_shards == shard_id.")
    args = parser.parse_args()
    assert 0 <= args.shard_id < args.num_shards, "shard_id must be in [0, num_shards)"

    modeldir = f'r{args.replace}_{args.model_name.replace("/", "_")}'
    modeldir = f"n{args.noise_level}_{args.mode}_" + modeldir
    if args.corrupt_restated:
        modeldir += "_restated"
    output_dir = args.output_dir.format(model_name=modeldir)
    result_dir = f"{output_dir}/cases"
    os.makedirs(result_dir, exist_ok=True)

    tracer = MDMTracer(args.model_name, args.model_arch)
    print(tracer)

    def _to_numpy(v):
        if not torch.is_tensor(v):
            return v
        if v.dtype in (torch.bfloat16, torch.float16):
            v = v.float()
        return v.detach().cpu().numpy()

    if args.fact_file is None:
        knowns = KnownsDataset(DATA_DIR)
    else:
        knowns = load_facts(args.fact_file)

    noise_level = args.noise_level
    uniform_noise = False
    if isinstance(noise_level, str):
        if noise_level.startswith("s"):
            factor = float(noise_level[1:]) if len(noise_level) > 1 else 1.0
            noise_level = factor * collect_embedding_std(
                tracer, [k["subject"] for k in knowns]
            )
            print(f"Using noise_level {noise_level} to match model times {factor}")
        elif noise_level.startswith("u"):
            uniform_noise = True
            noise_level = float(noise_level[1:])
        else:
            raise NotImplementedError(
                f"noise_level {noise_level!r} not supported for MDM; use s<factor> or u<level>"
            )

    for fact_idx, knowledge in enumerate(tqdm(knowns)):
        if args.limit is not None and fact_idx >= args.limit:
            break
        if args.num_shards > 1 and (fact_idx % args.num_shards) != args.shard_id:
            continue
        known_id = knowledge["known_id"]
        for kind in None, "mlp", "attn":
            kind_suffix = f"_{kind}" if kind else ""
            filename = f"{result_dir}/knowledge_{known_id}{kind_suffix}.npz"
            if not os.path.isfile(filename):
                if args.mode == "single":
                    result = calculate_hidden_flow_mdm_single(
                        tracer,
                        knowledge["prompt"],
                        knowledge["subject"],
                        samples=args.samples,
                        gen_length=args.gen_length,
                        expect=knowledge["attribute"],
                        kind=kind,
                        noise=noise_level,
                        uniform_noise=uniform_noise,
                        replace=args.replace,
                        corrupt_restated=args.corrupt_restated,
                    )
                else:  # trajectory
                    result = calculate_hidden_flow_mdm_trajectory(
                        tracer,
                        knowledge["prompt"],
                        knowledge["subject"],
                        target_token=knowledge["attribute"],
                        samples=args.samples,
                        gen_length=args.gen_length,
                        block_length=args.block_length,
                        num_steps_per_block=args.num_steps_per_block,
                        kind=kind,
                        noise=noise_level,
                        uniform_noise=uniform_noise,
                        replace=args.replace,
                        corrupt_restated=args.corrupt_restated,
                    )
                numpy_result = {k: _to_numpy(v) for k, v in result.items()}
                numpy.savez(filename, **numpy_result)
            else:
                numpy_result = numpy.load(filename, allow_pickle=True)
            if not numpy_result["correct_prediction"]:
                tqdm.write(f"Skipping {knowledge['prompt']}")
                continue


if __name__ == "__main__":
    main()
