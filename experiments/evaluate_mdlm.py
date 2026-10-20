"""Knowledge-editing evaluation on LLaDA (masked diffusion model).

Pipeline
--------
1. Load CounterFact (or a custom JSON file in the same format, e.g. the KAMEL
   sets under data/kamel/).
2. Optionally apply an editor to all facts at once:
     --use_mdm_compute_z : MEMIT adapted to masked prediction (MEMIT† in the paper)
     --use_aug_compute_z : MEMIT† + intermediate-state correction (+Corr.)
3. For each fact, generate on three prompt sets and score by case-insensitive
   substring match:
     - efficacy:       requested_rewrite.prompt.format(subject)  → expect target_new
     - generalization: paraphrase_prompts                         → expect target_new
     - specificity:    neighborhood_prompts                       → expect target_true
4. Write per-sample JSON + summary.json under results/MDLM/<run_name>/.

LLaDA generation always uses full-sequence forwards (no KV cache).
"""

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from baselines.memit import MEMITHyperParams
from baselines.memit.memit_main import apply_memit_to_model
from experiments.utils import _enable_run_logging
from mdlm import LLaDA1Backend
from mdlm.backends.llada1 import EOS_ID, MASK_ID
from mdlm.config import EvalConfig
from mdlm.utils import get_num_transfer_tokens, sample_tokens
from util.globals import DATA_DIR, HPARAMS_DIR, RESULTS_DIR

DEFAULT_MODEL = "GSAI-ML/LLaDA-8B-Instruct"

# Editor registry. PRE_EDIT / PRE_EDIT_KNOWN run no edit; the rest apply an
# editor in-place between pre-edit and post-edit measurement.
#
# - PRE_EDIT:       summary efficacy/generalization use target_new   (baseline; 0 expected)
# - PRE_EDIT_KNOWN: summary efficacy/generalization use target_true  (known set probe)
# - MEMIT:          mass-editing; combine with --use_mdm_compute_z / --use_aug_compute_z
# Both no-op modes generate identical text; only the substring target for the
# headline metric differs. Per-sample JSON always records hits against both
# targets so either lens is available post-hoc.
ALG_DICT = {
    "PRE_EDIT": None,
    "PRE_EDIT_KNOWN": None,
    "MEMIT": apply_memit_to_model,
}

HPARAM_CLASS = {
    "MEMIT": MEMITHyperParams,
}

# alg_names that are not actual editors (no model weights modified).
_NOOP_ALGS = {"PRE_EDIT", "PRE_EDIT_KNOWN"}


# Which masked position to commit at each denoising step (token choice stays argmax).
#   confidence: top-1 prob (LLaDA default) | margin: top1-top2 | entropy: lowest entropy
#   random: uniform random position     | l2r: leftmost masked first
_REMASK_STRATEGY = "confidence"
# Optional parallel-commit schedule for target-aware eval, e.g. "2,1" = commit 2 tokens at step 1, then 1.
# None = one token per step (default). If the schedule sums to less than the mask budget, 1s are appended.
_TRANSFER_SCHEDULE = None


def _remask_scores(logits: torch.Tensor, x0_p: torch.Tensor) -> torch.Tensor:
    """Per-position score; the highest-scoring still-masked position is committed."""
    s = _REMASK_STRATEGY
    if s == "confidence":
        return x0_p
    probs = torch.softmax(logits.float(), dim=-1)
    if s == "margin":
        top2 = torch.topk(probs, 2, dim=-1).values
        return (top2[..., 0] - top2[..., 1]).to(x0_p.dtype)
    if s == "entropy":
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(-1)
        return (-ent).to(x0_p.dtype)
    if s == "random":
        return torch.rand_like(x0_p)
    if s == "l2r":
        L = x0_p.shape[-1]
        return (-torch.arange(L, device=x0_p.device, dtype=torch.float32)).expand_as(x0_p).to(x0_p.dtype)
    raise ValueError(f"unknown remask strategy {s!r}")


@torch.no_grad()
def generate_llada(
    backend: LLaDA1Backend,
    prompt: str,
    config: EvalConfig,
    n_tokens_to_generate: int | None = None,
) -> tuple[str, str]:
    """Run LLaDA generation for one prompt.

    Args:
      n_tokens_to_generate: if set, override config.max_gen / block_size / steps
        with a single-block plan of length n_tokens (one mask token per step).
        Used by target-aware-mask mode to keep the generation budget tight to
        the target length, eliminating EOS padding noise.

    Returns (text, text_with_special):
      text:              skip_special_tokens=True  (used for substring match)
      text_with_special: skip_special_tokens=False (debug view; shows EOS/EOT padding)
    """
    tokenizer = backend.tokenizer
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(backend.model.device)
    prompt_length = input_ids.shape[1]

    if n_tokens_to_generate is not None:
        gen_len = max(int(n_tokens_to_generate), 1)
        block_size = gen_len
        steps = gen_len
        if _TRANSFER_SCHEDULE:
            sched = list(_TRANSFER_SCHEDULE)
            if sum(sched) < gen_len:
                sched += [1] * (gen_len - sum(sched))
            steps = len(sched)
    else:
        gen_len = config.max_gen
        block_size = config.block_size
        steps = min(config.steps, config.max_gen)

    plan = backend.plan_generation(prompt_length, gen_len, block_size)

    x = torch.full(
        (1, plan.total_length),
        backend.mask_id,
        dtype=torch.long,
        device=backend.model.device,
    )
    x[:, :prompt_length] = input_ids

    if n_tokens_to_generate is not None and _TRANSFER_SCHEDULE:
        transfer_schedule = torch.tensor(sched, dtype=torch.int64)
    else:
        transfer_schedule = get_num_transfer_tokens(block_size, steps)

    gen_state = backend.prepare_generation(x, plan.num_blocks, block_size, prompt_length)

    for num_block in plan.block_indices:
        block_state = backend.prepare_block(x, num_block, block_size, gen_state)
        block_start = block_state.block_start

        for step in range(steps):
            active = x[:, block_start : block_start + block_size] == backend.mask_id
            if active.sum() == 0:
                break

            outputs = backend.forward_block_step(
                x, num_block, block_size, block_state, gen_state
            )
            x0, x0_p = sample_tokens(outputs.logits)
            scores = _remask_scores(outputs.logits, x0_p)

            confidences = torch.where(
                active.to(x0_p.device),
                scores,
                torch.tensor(-torch.inf, device=x0_p.device),
            )
            k = min(int(transfer_schedule[step].item()), int(active.sum().item()))
            _, topk_idx = torch.topk(confidences, k, dim=-1)

            for b in range(x.shape[0]):
                for pos_local in topk_idx[b].tolist():
                    x[b, block_start + pos_local] = x0[b, pos_local]

        backend.finalize_block(x, num_block, block_size, block_state, gen_state)

    gen_ids = x[0, prompt_length:].tolist()
    return (
        tokenizer.decode(gen_ids, skip_special_tokens=True),
        tokenizer.decode(gen_ids, skip_special_tokens=False),
    )


def substring_match(generated: str, target: str) -> bool:
    return target.strip().lower() in generated.strip().lower()


def evaluate_sample(
    backend: LLaDA1Backend,
    sample: dict,
    config: EvalConfig,
    target_aware_mask: bool = False,
) -> dict:
    rewrite = sample["requested_rewrite"]
    subject = rewrite["subject"]
    target_new = rewrite["target_new"]["str"]
    target_true = rewrite["target_true"]["str"]

    main_prompt = rewrite["prompt"].format(subject)
    paraphrase_prompts = sample.get("paraphrase_prompts", [])
    neighborhood_prompts = sample.get("neighborhood_prompts", [])

    if target_aware_mask:
        # mask budget = max(target_new tokens, target_true tokens). One
        # generation per prompt still covers both targets via substring match.
        # Leading space matters: BPE tokenizers distinguish "French" (word-
        # initial) from " French" (continuation, "ĠFrench"). The mask slot
        # right after a prompt like "...is" expects the continuation form,
        # which often has a different token count (e.g., "piano" is 2 tokens
        # but " piano" is 1). Tokenize with leading space to match the natural
        # continuation length.
        tok = backend.tokenizer
        n_new = len(tok(" " + target_new.strip(), return_tensors="pt").input_ids[0])
        n_true = len(tok(" " + target_true.strip(), return_tensors="pt").input_ids[0])
        n_tokens = max(n_new, n_true)
    else:
        n_tokens = None  # use config.max_gen / block_size / steps

    eff_gen, eff_raw = generate_llada(backend, main_prompt, config, n_tokens)
    eff_hit_new = substring_match(eff_gen, target_new)
    eff_hit_true = substring_match(eff_gen, target_true)

    para_pairs = [generate_llada(backend, p, config, n_tokens) for p in paraphrase_prompts]
    para_gens = [g for g, _ in para_pairs]
    para_raws = [r for _, r in para_pairs]
    para_hits_new = [substring_match(g, target_new) for g in para_gens]
    para_hits_true = [substring_match(g, target_true) for g in para_gens]

    neigh_pairs = [generate_llada(backend, p, config, n_tokens) for p in neighborhood_prompts]
    neigh_gens = [g for g, _ in neigh_pairs]
    neigh_raws = [r for _, r in neigh_pairs]
    # Specificity targets target_true regardless of mode (preservation of
    # unrelated facts); neighborhood prompts are about other subjects.
    neigh_hits = [substring_match(g, target_true) for g in neigh_gens]

    def _rate(hits: list[bool]) -> float:
        return (sum(hits) / len(hits)) if hits else 0.0

    return {
        "case_id": sample["case_id"],
        "subject": subject,
        "target_new": target_new,
        "target_true": target_true,
        "efficacy": {
            "prompt": main_prompt,
            "generation": eff_gen,
            "generation_raw": eff_raw,
            "hit_target_new": eff_hit_new,
            "hit_target_true": eff_hit_true,
        },
        "generalization": {
            "prompts": paraphrase_prompts,
            "generations": para_gens,
            "generations_raw": para_raws,
            "hits_target_new": para_hits_new,
            "hits_target_true": para_hits_true,
            "rate_target_new": _rate(para_hits_new),
            "rate_target_true": _rate(para_hits_true),
        },
        "specificity": {
            "prompts": neighborhood_prompts,
            "generations": neigh_gens,
            "generations_raw": neigh_raws,
            "hits": neigh_hits,
            "rate": _rate(neigh_hits),
        },
    }


def load_dataset(custom_ds_path: str | None, size_limit: int | None) -> list[dict]:
    if custom_ds_path:
        with open(custom_ds_path) as f:
            data = json.load(f)
    else:
        with open(Path(DATA_DIR) / "multi_counterfact.json") as f:
            data = json.load(f)
    if size_limit is not None:
        data = data[:size_limit]
    return data


def run_eval_pass(
    backend: LLaDA1Backend,
    data: list[dict],
    config: EvalConfig,
    out_dir: Path,
    suffix: str,
    headline_target: str,
    target_aware_mask: bool = False,
) -> dict[str, float]:
    """Single evaluation pass over `data`.

    Writes per-sample JSON as sample_<case_id><suffix>.json and returns
    aggregated rates. **Both targets (target_new, target_true) are aggregated** so
    that the pre-edit pass can also report target_true-based rates (= PRE_EDIT_KNOWN:
    'does LLaDA already know the original fact').
    """
    eff_new, eff_true = [], []
    gen_new, gen_true = [], []
    spec_rates: list[float] = []

    for sample in tqdm(data, desc=f"Eval{suffix or ' (single)'}"):
        result = evaluate_sample(backend, sample, config, target_aware_mask=target_aware_mask)
        (out_dir / f"sample_{result['case_id']}{suffix}.json").write_text(
            json.dumps(result, indent=2)
        )
        eff_new.append(int(result["efficacy"]["hit_target_new"]))
        eff_true.append(int(result["efficacy"]["hit_target_true"]))
        gen_new.append(result["generalization"]["rate_target_new"])
        gen_true.append(result["generalization"]["rate_target_true"])
        spec_rates.append(result["specificity"]["rate"])

    def _mean(xs):
        return (sum(xs) / len(xs)) if xs else 0.0

    eff_n = _mean(eff_new); eff_t = _mean(eff_true)
    gen_n = _mean(gen_new); gen_t = _mean(gen_true)
    return {
        # backward-compatible: based on the headline target (usually target_new post-edit)
        "efficacy_rate": eff_t if headline_target == "target_true" else eff_n,
        "generalization_rate": gen_t if headline_target == "target_true" else gen_n,
        "specificity_rate": _mean(spec_rates),
        # report both targets separately
        "efficacy_rate_target_new": eff_n,
        "efficacy_rate_target_true": eff_t,
        "generalization_rate_target_new": gen_n,
        "generalization_rate_target_true": gen_t,
    }


def build_llada_context_templates(
    backend: LLaDA1Backend,
    config: EvalConfig,
    seed_prompts: list[str] | None = None,
    n_gen_per_seed: int = 1,
) -> list[list[str]]:
    """LLaDA-friendly replacement for baselines.memit's get_context_templates.

    AR get_context_templates uses generate_fast (AR with kvcache), which LLaDA
    rejects (`assert not use_cache, "kvcache is not supported for MDM"`). This
    helper generates the same shape of cache (List[List[str]]) using
    generate_llada, so the AR MEMIT machinery can consume it unchanged via
    `baselines.memit.memit_main.CONTEXT_TEMPLATES_CACHE` pre-fill.

    Output shape matches the original: an identity group + a generated group.
    Each generated phrase is wrapped as "<generated>. {}" so the {} slot accepts
    the subject prompt downstream.
    """
    seeds = seed_prompts or ["The", "Therefore", "Because", "I", "You"]
    templates: list[list[str]] = [["{}"]]
    group: list[str] = []
    for seed in seeds:
        for _ in range(n_gen_per_seed):
            text, _ = generate_llada(backend, seed, config)
            phrase = text.strip().replace("{", " ").replace("}", " ")
            group.append(f"{phrase}. {{}}")
    templates.append(group)
    return templates


def build_editor_requests(data: list[dict]) -> list[dict]:
    """Convert CounterFact samples to the request format expected by AR editors
    (MEMIT / ROME / AlphaEdit / SUIT). Keep `target_new` as a dict (with "str")
    because execute_memit pre-processes that field in-place.
    """
    return [
        {
            "prompt": s["requested_rewrite"]["prompt"],
            "subject": s["requested_rewrite"]["subject"],
            "target_new": s["requested_rewrite"]["target_new"],
        }
        for s in data
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alg_name", default="PRE_EDIT", choices=list(ALG_DICT.keys()))
    parser.add_argument("--model_name", default=DEFAULT_MODEL)
    parser.add_argument(
        "--hparams_fname",
        default=None,
        help="Editor hparams JSON under hparams/<ALG>/. Defaults to <model_basename>.json.",
    )
    parser.add_argument(
        "--custom_ds_path",
        default=None,
        help="Optional JSON file (CounterFact-format). If unset, loads data/multi_counterfact.json.",
    )
    parser.add_argument("--dataset_size_limit", type=int, default=None)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_gen", type=int, default=32)
    parser.add_argument("--block_size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--transfer_schedule", default=None,
                        help="Parallel-commit schedule for target-aware eval, e.g. '2,1' (tokens committed per step).")
    parser.add_argument("--remask_strategy", default="confidence",
                        choices=["confidence", "margin", "entropy", "random", "l2r"],
                        help="Which masked position to commit per step (eval only; token choice stays argmax).")
    parser.add_argument(
        "--skip_pre_eval",
        action="store_true",
        help="Skip the pre-edit evaluation pass (only meaningful for editor modes). Useful when you already have pre results.",
    )
    parser.add_argument(
        "--v_lr",
        type=float,
        default=None,
        help="Override hparams.v_lr if set (editor modes only).",
    )
    parser.add_argument(
        "--v_num_grad_steps",
        type=int,
        default=None,
        help="Override hparams.v_num_grad_steps if set (editor modes only).",
    )
    parser.add_argument(
        "--clamp_norm_factor",
        type=float,
        default=None,
        help="Override hparams.clamp_norm_factor if set. Use a very large value (e.g. 1e6) to effectively disable the L2-ball projection on delta.",
    )
    parser.add_argument(
        "--layers",
        default=None,
        help="comma-separated layer indices override hparams.layers (e.g., '4,5,6,7,8').",
    )
    parser.add_argument(
        "--fact_token",
        default=None,
        help="Override hparams.fact_token. 'last' / 'subject_first' / 'subject_last' / 'subject_first_after_last'.",
    )
    parser.add_argument(
        "--layer_sweep",
        action="store_true",
        help=(
            "Sliding-window 29 layer combos (size=4) sweep: [0-3], [1-4], ..., [28-31]. "
            "Model loaded once, pre eval (eval_grid) runs once, then 29 × (weight restore "
            "+ edit + post eval). Results nested under summary.layer_sweep[combo_name]. "
            "Implies --no_save_deltas (29 × 200MB too large)."
        ),
    )
    parser.add_argument(
        "--sweep_size",
        type=int,
        default=None,
        help="Limit the number of combos in layer_sweep (for sanity checks). None means 29 (all).",
    )
    parser.add_argument(
        "--load_deltas",
        default=None,
        help=(
            "Path to a previously saved deltas.pt. If given, skip the compute_z/execute_memit "
            "step, apply these deltas in-place to the model weights, and only run evaluation."
        ),
    )
    parser.add_argument(
        "--no_save_deltas",
        action="store_true",
        help=(
            "Disable saving of edit deltas (rank-decomposed: adj_k, resid per layer) "
            "to <run_dir>/deltas.pt. By default deltas are saved so the edit can be "
            "reapplied later without re-running compute_z."
        ),
    )
    parser.add_argument(
        "--use_mdm_compute_z",
        action="store_true",
        help=(
            "Replace MEMIT's AR compute_z with the MDLM-aware variant: the "
            "target prefix in the optimisation input is replaced with [MASK] "
            "tokens, aligning the training distribution with LLaDA's masked "
            "diffusion generation forward path."
        ),
    )
    parser.add_argument(
        "--use_aug_compute_z",
        action="store_true",
        help=(
            "Replace MEMIT's compute_z with the MDM-aware *augmented* variant "
            "(mdlm/compute_z_mdm_aug.py). At each grad step, samples k ∈ "
            "{0..N-1} uniformly and reveals k of N target positions with their "
            "actual tokens, training delta to be robust across all stages of "
            "MDM denoising. Implies --use_mdm_compute_z (also patches "
            "execute_memit). For N=1 reduces exactly to compute_z_mdm."
        ),
    )
    parser.add_argument(
        "--aug_k_strategy",
        default="multi_k_sum",
        choices=["uniform", "k0_weighted", "curriculum", "inverse_curriculum", "blockwise", "n_aware", "multi_k_sum", "gen_trace", "adaptive"],
        help=(
            "Augmentation k-sampling strategy (only used with --use_aug_compute_z). "
            "'multi_k_sum': k cycles through 0..N-1 in order (default). "
            "'uniform': k ~ Uniform{0..N-1}. "
            "'k0_weighted': with prob --aug_k0_weight pick k=0, else Uniform{1..N-1}. "
            "'curriculum': first half iters k=0, second half Uniform{0..N-1}. "
            "'inverse_curriculum': first half Uniform{0..N-1}, second half k=0 (anchor at end). "
            "'blockwise': 5 equal blocks with plan [0,0,1,1,N-1]."
        ),
    )
    parser.add_argument(
        "--aug_k0_weight",
        type=float,
        default=0.5,
        help="Weight on k=0 when --aug_k_strategy=k0_weighted (default 0.5).",
    )
    parser.add_argument(
        "--aug_pos_weight",
        type=str,
        default="",
        help=(
            "Per-target-position loss weight (comma-separated, e.g. '2,1,1'). "
            "Default empty = uniform 1.0. If fewer values than N, missing positions "
            "default to 1.0. Use to upweight pos 0 learning."
        ),
    )
    parser.add_argument(
        "--aug_reveal_policy",
        default="random",
        choices=["random", "confidence", "exclude_pos0", "sequential"],
        help=(
            "How to choose which k positions to reveal (default 'random'). "
            "'confidence': sort by clean-model target prob, reveal top-k. "
            "'exclude_pos0': never reveal position 0 (always supervise it)."
        ),
    )
    parser.add_argument(
        "--aug_n_aware_ratios",
        type=str,
        default="",
        help=(
            "Override n_aware per-k probabilities (comma-separated, must sum to 1.0). "
            "E.g. '0.8,0.15,0.05' for N=3 heavy k=0. Last bucket spreads over k=last..N-1 "
            "for N > len(ratios). Empty = hardcoded defaults (N=2: 70:30, N=3: 60:30:10, ...). "
            "Time-varying: 'EARLY|LATE' (pipe-separated) applies EARLY in first half iters, LATE in second half. "
            "E.g. '0.2,0.3,0.5|0.8,0.15,0.05' = curriculum easy(k=2 heavy) → hard(k=0 heavy)."
        ),
    )
    parser.add_argument(
        "--eval_grid",
        action="store_true",
        help=(
            "After a single edit, evaluate post-edit (and pre-edit) under "
            "multiple gen_params settings on the same model state. The grid "
            "is hardcoded: target_aware mask + four (block_size/max_gen/steps) "
            "combinations. Overrides --target_aware_mask / --max_gen / etc. "
            "(those are still passed but ignored except as fallback)."
        ),
    )
    parser.add_argument(
        "--target_aware_mask",
        action="store_true",
        help=(
            "If set, generate exactly max(len(target_new), len(target_true)) "
            "tokens per prompt (single block, one token per step). Eliminates "
            "EOS padding noise and aligns generation distribution with "
            "compute_z training distribution. Overrides --max_gen / "
            "--block_size / --steps for the generation call."
        ),
    )
    args = parser.parse_args()
    global _REMASK_STRATEGY, _TRANSFER_SCHEDULE
    _REMASK_STRATEGY = args.remask_strategy
    _TRANSFER_SCHEDULE = tuple(int(x) for x in args.transfer_schedule.split(",")) if args.transfer_schedule else None
    if args.remask_strategy == "random":
        torch.manual_seed(0)

    is_editor = args.alg_name not in _NOOP_ALGS
    if is_editor and args.alg_name not in HPARAM_CLASS:
        raise NotImplementedError(
            f"Editor '{args.alg_name}' is registered but no HPARAM_CLASS entry yet."
        )

    # --layer_sweep mode automatically enables --eval_grid and disables saving deltas:
    # storing 29 combos × 200MB+ of deltas is impractical, and the eval_grid grid is
    # used as-is for the post eval.
    if args.layer_sweep:
        if not args.eval_grid:
            print("[layer_sweep] auto-enabling --eval_grid")
            args.eval_grid = True
        if not args.no_save_deltas:
            print("[layer_sweep] auto-enabling --no_save_deltas (29 × deltas is too large)")
            args.no_save_deltas = True

    headline_target = "target_true" if args.alg_name == "PRE_EDIT_KNOWN" else "target_new"

    torch.manual_seed(args.seed)
    # Also seed Python's `random` module — used by mdlm/compute_z_mdm_aug.py
    # for partial-unmask state sampling (k ∈ {0..N-1}, reveal-position subset).
    import random as _random
    _random.seed(args.seed)

    out_dir = Path(RESULTS_DIR) / "MDLM" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    # Mirror all stdout/stderr into run_log.txt for the rest of the run.
    _enable_run_logging(out_dir)

    print(f"[{args.alg_name}] Loading {args.model_name} ...")
    backend = LLaDA1Backend(args.model_name, use_cache=False)

    config = EvalConfig(
        model_name_or_path=args.model_name,
        mask_id=MASK_ID,
        eos_id=EOS_ID,
        use_cache=False,
        block_size=args.block_size,
        steps=args.steps,
        max_gen=args.max_gen,
    )

    data = load_dataset(args.custom_ds_path, args.dataset_size_limit)
    print(f"Loaded {len(data)} samples")

    summary = {
        "alg_name": args.alg_name,
        "headline_target": headline_target,
        "model_name": args.model_name,
        "n_samples": len(data),
        # With target_aware_mask=True, generate_llada ignores max_gen/block_size/steps,
        # places only max(len(target_new), len(target_true)) mask tokens and runs that
        # many steps. The gen_params below are meaningless in that case.
        "target_aware_mask": args.target_aware_mask,
        "gen_params": {
            "max_gen": args.max_gen,
            "block_size": args.block_size,
            "steps": args.steps,
            "_note": "ignored when target_aware_mask=True (mask length = max target token count, 1 token/step)",
        },
    }

    if not is_editor:
        # Single pass (PRE_EDIT or PRE_EDIT_KNOWN).
        agg = run_eval_pass(backend, data, config, out_dir, suffix="", headline_target=headline_target, target_aware_mask=args.target_aware_mask)
        summary.update(agg)
    else:
        # pre-edit pass (skippable).
        # In eval_grid mode grid_pre measures every setting separately, so this
        # single pre eval would be redundant and wastefully run with default args
        # (max_gen=32). Hence skip it when eval_grid is on.
        pre = None
        if not args.skip_pre_eval and not args.eval_grid:
            pre = run_eval_pass(backend, data, config, out_dir, suffix="_pre", headline_target=headline_target, target_aware_mask=args.target_aware_mask)
        elif args.skip_pre_eval:
            print(f"[{args.alg_name}] --skip_pre_eval set; skipping pre-edit pass")

        # Load editor hparams.
        hparams_fname = args.hparams_fname or f"{args.model_name.split('/')[-1]}.json"
        hparams_path = Path(HPARAMS_DIR) / args.alg_name / hparams_fname
        hparams = HPARAM_CLASS[args.alg_name].from_json(str(hparams_path))
        summary["hparams_path"] = str(hparams_path)
        print(f"[{args.alg_name}] loaded hparams from {hparams_path}")
        overrides = {}
        if args.v_lr is not None:
            print(f"[{args.alg_name}] override v_lr: {hparams.v_lr} -> {args.v_lr}")
            hparams.v_lr = args.v_lr
            overrides["v_lr"] = args.v_lr
        if args.v_num_grad_steps is not None:
            print(f"[{args.alg_name}] override v_num_grad_steps: {hparams.v_num_grad_steps} -> {args.v_num_grad_steps}")
            hparams.v_num_grad_steps = args.v_num_grad_steps
            overrides["v_num_grad_steps"] = args.v_num_grad_steps
        if args.clamp_norm_factor is not None:
            print(f"[{args.alg_name}] override clamp_norm_factor: {hparams.clamp_norm_factor} -> {args.clamp_norm_factor}")
            hparams.clamp_norm_factor = args.clamp_norm_factor
            overrides["clamp_norm_factor"] = args.clamp_norm_factor
        if args.layers is not None:
            layers_override = [int(x) for x in args.layers.split(",")]
            print(f"[{args.alg_name}] override layers: {hparams.layers} -> {layers_override}")
            hparams.layers = layers_override
            overrides["layers"] = layers_override
        if args.fact_token is not None:
            print(f"[{args.alg_name}] override fact_token: {hparams.fact_token} -> {args.fact_token}")
            hparams.fact_token = args.fact_token
            overrides["fact_token"] = args.fact_token
        if overrides:
            summary["overrides"] = overrides

        # Pre-fill the AR editor's context-template cache with LLaDA-generated
        # phrases. This bypasses get_context_templates' internal generate_fast
        # call, which assumes AR kvcache and trips LLaDA's MDM assertion.
        if args.alg_name == "MEMIT":
            import baselines.memit.memit_main as _memit_mod
            _memit_mod.CONTEXT_TEMPLATES_CACHE = build_llada_context_templates(backend, config)
            print(f"[{args.alg_name}] pre-filled CONTEXT_TEMPLATES_CACHE with LLaDA phrases:")
            for grp in _memit_mod.CONTEXT_TEMPLATES_CACHE:
                for t in grp:
                    print(f"    {t!r}")

            # Optionally swap in the MDLM-aware compute_z AND execute_memit.
            # execute_memit imports compute_z at module load and apply_memit_to_model
            # imports execute_memit; we patch both attributes in-place.
            #
            # Why both: AR execute_memit measures cur_zs on raw prompts, which
            # in MDM differs from compute_z_mdm's target_init (mask-augmented
            # prompt) by ~250 units due to bidirectional attention. Patching
            # only compute_z leaves the targets = zs - cur_zs residual
            # dominated by that context-mismatch baseline; clamp etc. become
            # ineffective. The execute_memit_mdm variant aligns cur_zs with
            # the mask-augmented prompt so targets ≈ delta again.
            if args.use_aug_compute_z:
                # AUG variant: partial-unmask augmentation in compute_z. Also patches
                # execute_memit (the mask-augmented cur_zs is still required, same as
                # use_mdm_compute_z). Mutually exclusive with --use_mdm_compute_z;
                # if both are passed the aug version wins.
                #
                # CRITICAL: mdlm/execute_memit_mdm.py does
                #   `from mdlm.compute_z_mdm import compute_z`
                # at module import time and calls that imported name at line ~136.
                # Patching only `baselines.memit.memit_main.compute_z` is NOT enough
                # because execute_memit_mdm.compute_z (its module-level reference)
                # still points at the baseline mdm version. We must ALSO patch
                # `mdlm.execute_memit_mdm.compute_z`. (Without this fix the aug
                # path silently runs the baseline mdm compute_z — verified by
                # A==C identical post_edit on a 100-sample run.)
                import mdlm.execute_memit_mdm as _emm_mod
                from mdlm.compute_z_mdm_aug import compute_z as _aug_compute_z
                from mdlm.compute_z_mdm_aug import set_aug_strategy as _set_aug_strategy
                from mdlm.execute_memit_mdm import execute_memit as _mdm_execute_memit
                _memit_mod.compute_z = _aug_compute_z
                _memit_mod.execute_memit = _mdm_execute_memit
                _emm_mod.compute_z = _aug_compute_z  # ← key fix
                pos_weight_tuple = tuple(float(x) for x in args.aug_pos_weight.split(",")) if args.aug_pos_weight else ()
                # Time-varying: if "|" present, split into early/late segments.
                if args.aug_n_aware_ratios and "|" in args.aug_n_aware_ratios:
                    _early_str, _late_str = args.aug_n_aware_ratios.split("|", 1)
                    n_aware_ratios_tuple = tuple(float(x) for x in _early_str.split(","))
                    n_aware_ratios_late_tuple = tuple(float(x) for x in _late_str.split(","))
                else:
                    n_aware_ratios_tuple = tuple(float(x) for x in args.aug_n_aware_ratios.split(",")) if args.aug_n_aware_ratios else ()
                    n_aware_ratios_late_tuple = ()
                _set_aug_strategy(
                    args.aug_k_strategy,
                    args.aug_k0_weight,
                    pos_weight=pos_weight_tuple,
                    reveal_policy=args.aug_reveal_policy,
                    n_aware_ratios=n_aware_ratios_tuple,
                    n_aware_ratios_late=n_aware_ratios_late_tuple,
                )
                summary["compute_z_variant"] = "mdm_aug"
                summary["execute_memit_variant"] = "mdm"
                summary["aug_k_strategy"] = args.aug_k_strategy
                summary["aug_k0_weight"] = args.aug_k0_weight if args.aug_k_strategy == "k0_weighted" else None
                summary["aug_pos_weight"] = list(pos_weight_tuple) if pos_weight_tuple else None
                summary["aug_reveal_policy"] = args.aug_reveal_policy
                summary["aug_n_aware_ratios"] = list(n_aware_ratios_tuple) if n_aware_ratios_tuple else None
                summary["aug_n_aware_ratios_late"] = list(n_aware_ratios_late_tuple) if n_aware_ratios_late_tuple else None
                print(f"[{args.alg_name}] monkey-patched compute_z (AUG) + execute_memit -> mdlm.* (MDM-aware)")
                print(f"[{args.alg_name}] also patched mdlm.execute_memit_mdm.compute_z -> aug (avoids stale import)")
                print(f"[{args.alg_name}] aug k-strategy: {args.aug_k_strategy}" + (f" (k0_weight={args.aug_k0_weight})" if args.aug_k_strategy == "k0_weighted" else ""))
                if pos_weight_tuple:
                    print(f"[{args.alg_name}] aug pos_weight: {pos_weight_tuple}")
                if args.aug_reveal_policy != "random":
                    print(f"[{args.alg_name}] aug reveal_policy: {args.aug_reveal_policy}")
                if n_aware_ratios_tuple:
                    print(f"[{args.alg_name}] aug n_aware_ratios override: {n_aware_ratios_tuple}")
            elif args.use_mdm_compute_z:
                from mdlm.compute_z_mdm import compute_z as _mdm_compute_z
                from mdlm.execute_memit_mdm import execute_memit as _mdm_execute_memit
                _memit_mod.compute_z = _mdm_compute_z
                _memit_mod.execute_memit = _mdm_execute_memit
                summary["compute_z_variant"] = "mdm"
                summary["execute_memit_variant"] = "mdm"
                print(f"[{args.alg_name}] monkey-patched compute_z + execute_memit -> mdlm.* (MDM-aware)")
            else:
                summary["compute_z_variant"] = "ar"
                summary["execute_memit_variant"] = "ar"

        # ─────────────────────────────────────────────────────────────
        # Eval-grid mode: evaluate every gen_params setting on top of a single edit.
        # ─────────────────────────────────────────────────────────────
        if args.eval_grid:
            # name, (target_aware_mask, max_gen, block_size, steps)
            # LLaDA settings: target-aware (1 tok mask + 1 tok unmask) + 16/16/16 (16 tok, 1 tok/step).
            # Other settings such as 16_16_4 gave nearly the same results as 16_16_16
            # in earlier experiments, so only 16_16_16 is used here.
            grid = [
                ("taware",   True,  None, None, None),
                ("16_16_16", False, 16,   16,   16),
            ]

            # pre-edit measurement for each setting (model state before the edit)
            grid_pre = {}
            if not args.skip_pre_eval:
                for name, taware, mg, bs, st in grid:
                    cfg_g = EvalConfig(
                        model_name_or_path=args.model_name,
                        mask_id=MASK_ID, eos_id=EOS_ID, use_cache=False,
                        max_gen=mg if mg is not None else args.max_gen,
                        block_size=bs if bs is not None else args.block_size,
                        steps=st if st is not None else args.steps,
                    )
                    grid_pre[name] = run_eval_pass(
                        backend, data, cfg_g, out_dir,
                        suffix=f"_pre_{name}", headline_target=headline_target,
                        target_aware_mask=taware,
                    )

        requests = build_editor_requests(data)
        print(f"[{args.alg_name}] applying editor to {len(requests)} request(s) ...")

        import baselines.memit.memit_main as _memit_mod
        from baselines.memit.memit_main import upd_matrix_match_shape
        from util import nethook

        def _apply_memit_once(hparams_local) -> dict:
            """Run MEMIT compute_z + apply once and return the deltas (apply is in-place)."""
            if args.load_deltas is not None:
                deltas = torch.load(args.load_deltas, map_location="cpu")
                print(f"[{args.alg_name}] loaded deltas from {args.load_deltas} (skipping compute_z)")
                summary["loaded_deltas_path"] = args.load_deltas
            else:
                deltas = _memit_mod.execute_memit(
                    backend.model, backend.tokenizer, requests, hparams_local,
                )
            with torch.no_grad():
                for w_name, (key_mat, val_mat) in deltas.items():
                    key_mat = key_mat.to("cuda")
                    val_mat = val_mat.to("cuda")
                    upd_matrix = key_mat @ val_mat.T
                    w = nethook.get_parameter(backend.model, w_name)
                    upd_matrix = upd_matrix_match_shape(upd_matrix, w.shape)
                    w[...] += upd_matrix.float()
            return deltas

        def _post_eval_grid() -> dict:
            grid_post_local = {}
            for name, taware, mg, bs, st in grid:
                cfg_g = EvalConfig(
                    model_name_or_path=args.model_name,
                    mask_id=MASK_ID, eos_id=EOS_ID, use_cache=False,
                    max_gen=mg if mg is not None else args.max_gen,
                    block_size=bs if bs is not None else args.block_size,
                    steps=st if st is not None else args.steps,
                )
                grid_post_local[name] = run_eval_pass(
                    backend, data, cfg_g, out_dir,
                    suffix=f"_post_{name}", headline_target=headline_target,
                    target_aware_mask=taware,
                )
            return grid_post_local

        if args.layer_sweep:
            # === Layer-sweep mode ===
            # sliding window size=4, stride=1, layers 0..31 → up to 29 combos
            n_combos = args.sweep_size if args.sweep_size is not None else (32 - 4 + 1)
            sweep = [list(range(i, i + 4)) for i in range(0, n_combos)]
            print(f"[layer_sweep] {len(sweep)} combos: {sweep[0]} ... {sweep[-1]}")

            # backup all weights that might be edited
            all_sweep_layers = sorted({l for c in sweep for l in c})
            weight_names = [f"{hparams.rewrite_module_tmp.format(l)}.weight" for l in all_sweep_layers]
            print(f"[layer_sweep] backing up {len(weight_names)} weight tensors to CPU ...")
            orig_weights = {
                name: nethook.get_parameter(backend.model, name).detach().cpu().clone()
                for name in weight_names
            }

            summary["layer_sweep"] = {}
            if args.eval_grid and not args.skip_pre_eval:
                summary["pre_edit_grid"] = grid_pre  # shared by all combos

            for combo in sweep:
                combo_name = f"L{combo[0]}-{combo[-1]}"
                print(f"\n===== layer_sweep combo {combo_name}: {combo} =====")
                # restore weights
                with torch.no_grad():
                    for name, w_cpu in orig_weights.items():
                        w = nethook.get_parameter(backend.model, name)
                        w.copy_(w_cpu.to(w.device).to(w.dtype))
                hparams.layers = list(combo)
                # rename per-sample suffix so files don't clash across combos
                _suffix_marker = f"_{combo_name}"
                # edit
                _apply_memit_once(hparams)
                # post (with combo prefix in suffix)
                combo_post = {}
                for name, taware, mg, bs, st in grid:
                    cfg_g = EvalConfig(
                        model_name_or_path=args.model_name,
                        mask_id=MASK_ID, eos_id=EOS_ID, use_cache=False,
                        max_gen=mg if mg is not None else args.max_gen,
                        block_size=bs if bs is not None else args.block_size,
                        steps=st if st is not None else args.steps,
                    )
                    combo_post[name] = run_eval_pass(
                        backend, data, cfg_g, out_dir,
                        suffix=f"_post_{combo_name}_{name}",
                        headline_target=headline_target,
                        target_aware_mask=taware,
                    )
                entry = {"layers": list(combo), "post": combo_post}
                if not args.skip_pre_eval and args.eval_grid:
                    entry["delta"] = {
                        n: {k: combo_post[n][k] - grid_pre[n][k] for k in grid_pre[n]}
                        for n in combo_post
                    }
                summary["layer_sweep"][combo_name] = entry
        else:
            # Original single-edit path.
            if args.alg_name == "MEMIT":
                deltas = _apply_memit_once(hparams)
                if not args.no_save_deltas and args.load_deltas is None:
                    deltas_cpu = {
                        name: (k.detach().cpu(), v.detach().cpu())
                        for name, (k, v) in deltas.items()
                    }
                    deltas_path = out_dir / "deltas.pt"
                    torch.save(deltas_cpu, deltas_path)
                    print(f"[{args.alg_name}] saved deltas to {deltas_path}")
                    summary["deltas_path"] = str(deltas_path)
                print(f"[{args.alg_name}] New weights inserted into {list(deltas.keys())}")
            else:
                editor_fn = ALG_DICT[args.alg_name]
                backend.model, _ = editor_fn(backend.model, backend.tokenizer, requests, hparams)

            if args.eval_grid:
                grid_post = _post_eval_grid()
                summary["eval_grid"] = {}
                for name, taware, mg, bs, st in grid:
                    entry = {
                        "settings": {
                            "target_aware_mask": taware,
                            "max_gen": mg if mg is not None else args.max_gen,
                            "block_size": bs if bs is not None else args.block_size,
                            "steps": st if st is not None else args.steps,
                        },
                        "post_edit": grid_post[name],
                    }
                    if not args.skip_pre_eval:
                        entry["pre_edit"] = grid_pre[name]
                        entry["delta"] = {k: grid_post[name][k] - grid_pre[name][k] for k in grid_pre[name]}
                    summary["eval_grid"][name] = entry
            else:
                post = run_eval_pass(backend, data, config, out_dir, suffix="_post", headline_target=headline_target, target_aware_mask=args.target_aware_mask)
                summary["post_edit"] = post
                if pre is not None:
                    summary["pre_edit"] = pre
                    summary["delta"] = {k: post[k] - pre[k] for k in pre}

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
