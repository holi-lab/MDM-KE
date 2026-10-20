"""Dream (HKUNLP MDM) knowledge-editing evaluation.

Mirrors experiments/evaluate_mdlm.py but for Dream-v0-Instruct-7B (vendored at
mdlm/dream/). Same pipeline (PRE_EDIT / PRE_EDIT_KNOWN / MEMIT), same eval logic
(taware / eval_grid), same MEMIT monkey-patch (mdm or aug). Difference:
  - Model: mdlm.dream.DreamModel (not LLaDA1Backend)
  - Generation: model.diffusion_generate() with alg="maskgit_plus" (LLaDA-paired)
  - logit shift: handled inside diffusion_generate, not by caller
  - Special tokens: MASK_ID=151666, MASK_STR="<|mask|>", PAD/EOS=151643
  - No chat template (raw prompt, same as LLaDA evaluation)

Results land at: results/MDLM/<run_name>/ (alongside LLaDA runs; Dream is also MDM).
"""

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from baselines.memit import MEMITHyperParams
from baselines.memit.memit_main import apply_memit_to_model
from experiments.utils import _enable_run_logging
from mdlm.dream import (
    BOS_ID,
    EOS_ID,
    MASK_ID,
    MASK_STR,
    PAD_ID,
    DreamModel,
)
from util.globals import DATA_DIR, HPARAMS_DIR, RESULTS_DIR

DEFAULT_MODEL = "Dream-org/Dream-v0-Instruct-7B"


ALG_DICT = {
    "PRE_EDIT": None,
    "PRE_EDIT_KNOWN": None,
    "MEMIT": apply_memit_to_model,
}

HPARAM_CLASS = {
    "MEMIT": MEMITHyperParams,
}

_NOOP_ALGS = {"PRE_EDIT", "PRE_EDIT_KNOWN"}


@torch.no_grad()
def generate_dream(
    model: DreamModel,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    block_length: int,
    steps: int,
    alg: str = "maskgit_plus",
    alg_temp: float = 0.0,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    **_extra,
) -> tuple[str, str]:
    """Run Dream MDM generation for one prompt (no chat template).

    Returns (text, text_with_special):
      text:              skip_special_tokens=True  (used for substring match)
      text_with_special: skip_special_tokens=False (debug; shows EOS/PAD)
    """
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    prompt_length = input_ids.shape[1]
    # Dream's diffusion_generate handles all of (canvas init with MASK_ID,
    # logit shift, alg-based unmask, block stepping) internally.
    output = model.diffusion_generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        steps=steps,
        block_length=block_length,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        alg=alg,
        alg_temp=alg_temp,
    )
    # diffusion_generate returns the full canvas (prompt + generation). Trim the
    # prompt portion off so we only decode the new tokens.
    gen_ids = output.reshape(-1)[prompt_length:].tolist()
    return (
        tokenizer.decode(gen_ids, skip_special_tokens=True),
        tokenizer.decode(gen_ids, skip_special_tokens=False),
    )


def substring_match(generated: str, target: str) -> bool:
    return target.strip().lower() in generated.strip().lower()


def evaluate_sample(
    model: DreamModel,
    tokenizer,
    sample: dict,
    gen_kwargs: dict,
    target_aware_mask: bool = False,
) -> dict:
    """Evaluate one CounterFact sample (efficacy / generalization / specificity).

    `gen_kwargs` is the base generation config (max_new_tokens, block_length, steps,
    alg, alg_temp). For target_aware_mask=True we override max_new_tokens / steps /
    block_length to max(len(target_new), len(target_true)) per request.
    """
    rewrite = sample["requested_rewrite"]
    subject = rewrite["subject"]
    target_new = rewrite["target_new"]["str"]
    target_true = rewrite["target_true"]["str"]

    main_prompt = rewrite["prompt"].format(subject)
    paraphrase_prompts = sample.get("paraphrase_prompts", [])
    neighborhood_prompts = sample.get("neighborhood_prompts", [])
    if gen_kwargs.get("_skip_spec"):
        # Skip specificity generations (10 of 13 per-fact gens); spec fields
        # are recorded as empty lists / rate 0.0.
        neighborhood_prompts = []

    if target_aware_mask:
        # Same convention as evaluate_mdlm.py: leading-space tokenization to match
        # continuation form ("piano" vs " piano" tokenize differently).
        n_new = len(tokenizer(" " + target_new.strip(), return_tensors="pt").input_ids[0])
        n_true = len(tokenizer(" " + target_true.strip(), return_tensors="pt").input_ids[0])
        n_tokens = max(n_new, n_true)
        # Dream's diffusion_generate loop (generation_utils_block.py:479-484) starts
        # at i=1 and breaks at `i == steps_per_block`. With steps=1 the loop breaks
        # before any transfer happens (verified empirically: gen_raw='<|mask|>').
        # Use steps >= n_tokens + 1 so the schedule completes n_tokens transfers
        # (one per real step) before the terminating break iter.
        # `_target_buffer` (--eval_target_buffer) optionally adds extra mask
        # positions beyond the target length; the paper uses 0.
        n_budget = n_tokens + gen_kwargs.get("_target_buffer", 0)
        steps_eff = max(n_budget + 1, 2)
        gen_kwargs_eff = dict(gen_kwargs, max_new_tokens=n_budget, steps=steps_eff, block_length=n_budget)
        gen_kwargs_eff.pop("_target_buffer", None)
        gen_kwargs_eff.pop("_skip_spec", None)
    else:
        gen_kwargs_eff = {k: v for k, v in gen_kwargs.items() if k not in ("_target_buffer", "_skip_spec")}

    def _gen(p: str) -> tuple[str, str]:
        return generate_dream(model, tokenizer, p, **gen_kwargs_eff)

    eff_gen, eff_raw = _gen(main_prompt)
    eff_hit_new = substring_match(eff_gen, target_new)
    eff_hit_true = substring_match(eff_gen, target_true)

    para_pairs = [_gen(p) for p in paraphrase_prompts]
    para_gens = [g for g, _ in para_pairs]
    para_raws = [r for _, r in para_pairs]
    para_hits_new = [substring_match(g, target_new) for g in para_gens]
    para_hits_true = [substring_match(g, target_true) for g in para_gens]

    neigh_pairs = [_gen(p) for p in neighborhood_prompts]
    neigh_gens = [g for g, _ in neigh_pairs]
    neigh_raws = [r for _, r in neigh_pairs]
    # Specificity always targets target_true (preservation of unrelated facts).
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
    model: DreamModel,
    tokenizer,
    data: list[dict],
    gen_kwargs: dict,
    out_dir: Path,
    suffix: str,
    headline_target: str,
    target_aware_mask: bool = False,
) -> dict[str, float]:
    """Single eval pass; writes per-sample JSON, returns aggregate rates."""
    eff_new, eff_true = [], []
    gen_new, gen_true = [], []
    spec_rates: list[float] = []

    for sample in tqdm(data, desc=f"Eval{suffix or ' (single)'}"):
        result = evaluate_sample(model, tokenizer, sample, gen_kwargs, target_aware_mask=target_aware_mask)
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
        "efficacy_rate": eff_t if headline_target == "target_true" else eff_n,
        "generalization_rate": gen_t if headline_target == "target_true" else gen_n,
        "specificity_rate": _mean(spec_rates),
        "efficacy_rate_target_new": eff_n,
        "efficacy_rate_target_true": eff_t,
        "generalization_rate_target_new": gen_n,
        "generalization_rate_target_true": gen_t,
    }


def build_dream_context_templates(
    model: DreamModel,
    tokenizer,
    gen_kwargs: dict,
    seed_prompts: list[str] | None = None,
    n_gen_per_seed: int = 1,
) -> list[list[str]]:
    """Dream-friendly replacement for baselines.memit's get_context_templates.

    Mirrors build_llada_context_templates: generate `n_gen_per_seed` phrase per
    seed, wrap each as "<phrase>. {}" so the {} slot accepts the subject prompt
    downstream. Used to pre-fill memit_main.CONTEXT_TEMPLATES_CACHE.
    """
    seeds = seed_prompts or ["The", "Therefore", "Because", "I", "You"]
    templates: list[list[str]] = [["{}"]]
    group: list[str] = []
    # Use a short generation (~10 tokens) for context phrases; matches the AR
    # baseline's get_context_templates length budget.
    cg = dict(gen_kwargs, max_new_tokens=10, steps=10, block_length=10)
    for seed in seeds:
        for _ in range(n_gen_per_seed):
            text, _ = generate_dream(model, tokenizer, seed, **cg)
            phrase = text.strip().replace("{", " ").replace("}", " ")
            group.append(f"{phrase}. {{}}")
    templates.append(group)
    return templates


def build_editor_requests(data: list[dict]) -> list[dict]:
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
        "--hparams_fname", default=None,
        help="Editor hparams JSON under hparams/<ALG>/. Defaults to <model_basename>.json.",
    )
    parser.add_argument("--custom_ds_path", default=None)
    parser.add_argument("--dataset_size_limit", type=int, default=None)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--seed", type=int, default=42)

    # Default generation params (used when not target_aware_mask)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--block_length", type=int, default=32)
    parser.add_argument("--steps", type=int, default=32)

    # Dream generation algorithm
    parser.add_argument(
        "--dream_alg", default="maskgit_plus",
        choices=["maskgit_plus", "entropy", "topk_margin", "origin"],
        help=(
            "Dream diffusion_generate alg. 'maskgit_plus' (default) is LLaDA-paired "
            "(top-k by sampled-token prob). 'entropy' is Dream's native default."
        ),
    )
    parser.add_argument("--alg_temp", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)

    # Editor monkey-patch (same as evaluate_mdlm.py)
    parser.add_argument("--use_mdm_compute_z", action="store_true")
    parser.add_argument("--use_aug_compute_z", action="store_true")
    parser.add_argument(
        "--aug_k_strategy", default="multi_k_sum",
        choices=["uniform", "k0_weighted", "curriculum", "inverse_curriculum", "blockwise", "n_aware", "multi_k_sum", "gen_trace"],
    )
    parser.add_argument("--aug_k0_weight", type=float, default=0.5)
    parser.add_argument(
        "--aug_pos_weight", type=str, default="",
        help="Per-target-position loss weight (comma-separated). Empty = uniform 1.0.",
    )
    parser.add_argument(
        "--aug_reveal_policy", default="random",
        choices=["random", "confidence", "exclude_pos0", "sequential"],
    )
    parser.add_argument(
        "--mask_layout", default="default",
        choices=["default", "n_plus_4", "model_prefix"],
        help=(
            "compute_z mask layout (training-side). 'default'=N masks (tight). "
            "'n_plus_4'=N+buffer masks (matches Dream inference +4 budget). "
            "'model_prefix'=generate buffer prefix with model, prepend, then N masks."
        ),
    )
    parser.add_argument("--mask_layout_buffer", type=int, default=4)
    parser.add_argument(
        "--skip_spec_eval", action="store_true",
        help="Skip specificity (neighborhood) generations during eval; use for "
             "eff/gen-only runs (e.g. reveal-policy ablation) to cut eval cost.")
    parser.add_argument(
        "--eval_target_buffer", type=int, default=0,
        help="Extra mask positions for target_aware_mask eval: max_new = n_tokens + buffer. "
             "All paper results use 0 (suffix length = target length).",
    )
    parser.add_argument(
        "--loss_penalty_lambda", type=float, default=0.0,
        help="λ for sentence-ending token penalty in compute_z loss (0=off).",
    )
    parser.add_argument(
        "--loss_penalty_eos_only", action="store_true",
        help="If set, penalize only EOS (not punct/stopwords).",
    )
    parser.add_argument(
        "--aug_n_aware_ratios", type=str, default="",
        help=(
            "Override n_aware per-k probabilities (comma-separated, must sum to 1.0). "
            "Time-varying: 'EARLY|LATE' (pipe-separated). Empty = hardcoded defaults."
        ),
    )

    # Hparams override
    parser.add_argument("--v_lr", type=float, default=None)
    parser.add_argument("--v_num_grad_steps", type=int, default=None)
    parser.add_argument("--clamp_norm_factor", type=float, default=None)
    parser.add_argument("--kl_factor", type=float, default=None)
    parser.add_argument("--v_weight_decay", type=float, default=None)
    parser.add_argument("--mom2_update_weight", type=float, default=None)
    parser.add_argument("--layers", default=None, help="Comma-separated layer indices (override hparams.layers)")
    parser.add_argument(
        "--fact_token", default=None,
        choices=["last", "subject_first", "subject_last", "subject_first_after_last"],
    )

    # Save / load
    parser.add_argument("--no_save_deltas", action="store_true")
    parser.add_argument("--bare_context_only", action="store_true",
                        help="restrict the fitting context templates to a single '{}' (diagnostic)")
    parser.add_argument("--load_deltas", default=None)
    parser.add_argument("--skip_pre_eval", action="store_true")

    # Eval setting
    parser.add_argument("--target_aware_mask", action="store_true")
    parser.add_argument(
        "--eval_grid", action="store_true",
        help="Eval grid: taware + 16/16/16 (max_new=16, block=16, steps=16). Mirrors LLaDA's eval_grid.",
    )
    parser.add_argument(
        "--layer_sweep", action="store_true",
        help=(
            "Sliding window 4-layer sweep over Dream's 28 layers (= 25 combos total). "
            "Auto-enables --eval_grid + --no_save_deltas. Backs up affected weights "
            "to CPU once, restores per combo. Mirrors LLaDA's --layer_sweep."
        ),
    )
    parser.add_argument(
        "--sweep_size", type=int, default=None,
        help="Limit number of combos run starting from --sweep_start_idx (sanity).",
    )
    parser.add_argument(
        "--sweep_start_idx", type=int, default=0,
        help="Starting combo index (default 0). For parallel sweep across GPUs.",
    )
    args = parser.parse_args()

    # --layer_sweep mode automatically enables --eval_grid and disables saving deltas.
    # mirrors evaluate_mdlm.py logic.
    if args.layer_sweep:
        if not args.eval_grid:
            print("[layer_sweep] auto-enabling --eval_grid")
            args.eval_grid = True
        if not args.no_save_deltas:
            print("[layer_sweep] auto-enabling --no_save_deltas (25 × deltas is too large)")
            args.no_save_deltas = True

    is_editor = args.alg_name not in _NOOP_ALGS
    if is_editor and args.alg_name not in HPARAM_CLASS:
        raise NotImplementedError(
            f"Editor '{args.alg_name}' is registered but no HPARAM_CLASS entry yet."
        )

    headline_target = "target_true" if args.alg_name == "PRE_EDIT_KNOWN" else "target_new"

    torch.manual_seed(args.seed)
    import random as _random
    _random.seed(args.seed)

    out_dir = Path(RESULTS_DIR) / "MDLM" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    _enable_run_logging(out_dir)

    print(f"[{args.alg_name}] Loading {args.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = DreamModel.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16,
    ).eval().cuda()

    # Default generation kwargs (used when target_aware_mask=False).
    base_gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        block_length=args.block_length,
        steps=args.steps,
        alg=args.dream_alg,
        alg_temp=args.alg_temp,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        _target_buffer=args.eval_target_buffer,
        _skip_spec=args.skip_spec_eval,
    )

    data = load_dataset(args.custom_ds_path, args.dataset_size_limit)
    print(f"Loaded {len(data)} samples")

    summary = {
        "alg_name": args.alg_name,
        "headline_target": headline_target,
        "model_name": args.model_name,
        "n_samples": len(data),
        "target_aware_mask": args.target_aware_mask,
        "dream_alg": args.dream_alg,
        "alg_temp": args.alg_temp,
        "gen_params": {
            "max_new_tokens": args.max_new_tokens,
            "block_length": args.block_length,
            "steps": args.steps,
            "_note": "ignored when target_aware_mask=True (mask length = max target token count)",
        },
    }

    if not is_editor:
        agg = run_eval_pass(
            model, tokenizer, data, base_gen_kwargs, out_dir,
            suffix="", headline_target=headline_target,
            target_aware_mask=args.target_aware_mask,
        )
        summary.update(agg)
    else:
        pre = None
        if not args.skip_pre_eval and not args.eval_grid:
            pre = run_eval_pass(
                model, tokenizer, data, base_gen_kwargs, out_dir,
                suffix="_pre", headline_target=headline_target,
                target_aware_mask=args.target_aware_mask,
            )
        elif args.skip_pre_eval:
            print(f"[{args.alg_name}] --skip_pre_eval set; skipping pre-edit pass")

        # Load editor hparams
        hparams_fname = args.hparams_fname or f"{args.model_name.split('/')[-1]}.json"
        hparams_path = Path(HPARAMS_DIR) / args.alg_name / hparams_fname
        hparams = HPARAM_CLASS[args.alg_name].from_json(str(hparams_path))
        summary["hparams_path"] = str(hparams_path)
        print(f"[{args.alg_name}] loaded hparams from {hparams_path}")
        overrides = {}
        if args.v_lr is not None:
            hparams.v_lr = args.v_lr; overrides["v_lr"] = args.v_lr
        if args.v_num_grad_steps is not None:
            hparams.v_num_grad_steps = args.v_num_grad_steps; overrides["v_num_grad_steps"] = args.v_num_grad_steps
        if args.clamp_norm_factor is not None:
            hparams.clamp_norm_factor = args.clamp_norm_factor; overrides["clamp_norm_factor"] = args.clamp_norm_factor
        if args.kl_factor is not None:
            hparams.kl_factor = args.kl_factor; overrides["kl_factor"] = args.kl_factor
        if args.v_weight_decay is not None:
            hparams.v_weight_decay = args.v_weight_decay; overrides["v_weight_decay"] = args.v_weight_decay
        if args.mom2_update_weight is not None:
            hparams.mom2_update_weight = args.mom2_update_weight; overrides["mom2_update_weight"] = args.mom2_update_weight
        if args.layers is not None:
            hparams.layers = [int(x) for x in args.layers.split(",")]
            overrides["layers"] = hparams.layers
        if args.fact_token is not None:
            hparams.fact_token = args.fact_token; overrides["fact_token"] = args.fact_token
        if overrides:
            summary["overrides"] = overrides

        if args.alg_name == "MEMIT":
            import baselines.memit.memit_main as _memit_mod
            if args.bare_context_only:
                # mechanism check: restrict the fitting context to a single bare '{}'
                _memit_mod.CONTEXT_TEMPLATES_CACHE = [["{}"]]
            else:
                _memit_mod.CONTEXT_TEMPLATES_CACHE = build_dream_context_templates(
                    model, tokenizer, base_gen_kwargs,
                )
            print(f"[{args.alg_name}] pre-filled CONTEXT_TEMPLATES_CACHE with Dream phrases:")
            for grp in _memit_mod.CONTEXT_TEMPLATES_CACHE:
                for t in grp:
                    print(f"    {t!r}")

            # Mask layout (training-side) — apply to both compute_z variants.
            from mdlm.compute_z_mdm import set_mask_layout as _set_mask_layout
            _set_mask_layout(args.mask_layout, args.mask_layout_buffer)
            summary["mask_layout"] = args.mask_layout
            summary["mask_layout_buffer"] = args.mask_layout_buffer
            print(f"[{args.alg_name}] mask_layout = {args.mask_layout} (buffer={args.mask_layout_buffer})")

            # Loss penalty (α) — pushes down EOS/punct/stopwords at target positions
            if args.loss_penalty_lambda > 0:
                if args.loss_penalty_eos_only:
                    end_strs = []  # only EOS via eos_token_id
                else:
                    end_strs = [".", ",", "?", "!", " of", " the", " a", " with",
                                " and", " is", " in", " to", " for", " on",
                                " from", " as", " by", " at", " that"]
                end_ids = []
                for s in end_strs:
                    ids = tokenizer(s, add_special_tokens=False).input_ids
                    if len(ids) == 1:
                        end_ids.append(ids[0])
                if tokenizer.eos_token_id is not None:
                    end_ids.append(tokenizer.eos_token_id)
                end_ids = list(set(end_ids))
                from mdlm.compute_z_mdm import set_loss_penalty as _set_loss_penalty
                _set_loss_penalty(args.loss_penalty_lambda, tuple(end_ids))
                summary["loss_penalty_lambda"] = args.loss_penalty_lambda
                summary["loss_penalty_eos_only"] = args.loss_penalty_eos_only
                summary["loss_penalty_token_count"] = len(end_ids)
                print(f"[{args.alg_name}] loss penalty: λ={args.loss_penalty_lambda}, {len(end_ids)} tokens (eos_only={args.loss_penalty_eos_only})")

            # Monkey-patch (same logic as evaluate_mdlm.py).
            if args.use_aug_compute_z:
                import mdlm.execute_memit_mdm as _emm_mod
                from mdlm.compute_z_mdm_aug import compute_z as _aug_compute_z
                from mdlm.compute_z_mdm_aug import set_aug_strategy as _set_aug_strategy
                from mdlm.execute_memit_mdm import execute_memit as _mdm_execute_memit
                _memit_mod.compute_z = _aug_compute_z
                _memit_mod.execute_memit = _mdm_execute_memit
                _emm_mod.compute_z = _aug_compute_z
                pos_weight_tuple = tuple(float(x) for x in args.aug_pos_weight.split(",")) if args.aug_pos_weight else ()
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
                print(f"[{args.alg_name}] monkey-patched compute_z (AUG) + execute_memit -> mdlm.*")
                print(f"[{args.alg_name}] aug k-strategy: {args.aug_k_strategy}")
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

        # eval_grid setup (parallel to evaluate_mdlm.py)
        # For Dream: taware (1 tok/step, target len) + 16/16/16 (16 tokens, 16 steps).
        if args.eval_grid:
            grid = [
                ("taware",   True,  None, None, None),
                ("16_16_16", False, 16,   16,   16),
            ]
            grid_pre = {}
            if not args.skip_pre_eval:
                for name, taware, mg, bl, st in grid:
                    cfg_g = dict(
                        base_gen_kwargs,
                        max_new_tokens=mg if mg is not None else args.max_new_tokens,
                        block_length=bl if bl is not None else args.block_length,
                        steps=st if st is not None else args.steps,
                    )
                    grid_pre[name] = run_eval_pass(
                        model, tokenizer, data, cfg_g, out_dir,
                        suffix=f"_pre_{name}", headline_target=headline_target,
                        target_aware_mask=taware,
                    )

        requests = build_editor_requests(data)
        print(f"[{args.alg_name}] applying editor to {len(requests)} request(s) ...")

        import baselines.memit.memit_main as _memit_mod
        from baselines.memit.memit_main import upd_matrix_match_shape
        from util import nethook

        def _apply_memit_once(hparams_local) -> dict:
            if args.load_deltas is not None:
                deltas = torch.load(args.load_deltas, map_location="cpu")
                print(f"[{args.alg_name}] loaded deltas from {args.load_deltas} (skipping compute_z)")
                summary["loaded_deltas_path"] = args.load_deltas
            else:
                deltas = _memit_mod.execute_memit(
                    model, tokenizer, requests, hparams_local,
                )
            with torch.no_grad():
                for w_name, (key_mat, val_mat) in deltas.items():
                    key_mat = key_mat.to("cuda")
                    val_mat = val_mat.to("cuda")
                    upd_matrix = key_mat @ val_mat.T
                    w = nethook.get_parameter(model, w_name)
                    upd_matrix = upd_matrix_match_shape(upd_matrix, w.shape)
                    w[...] += upd_matrix.float()
            return deltas

        if args.layer_sweep:
            # === Layer-sweep mode (Dream: 28 layers, sliding window 4 → 25 combos) ===
            TOTAL_LAYERS = 28
            COMBO_SIZE = 4
            n_combos_total = TOTAL_LAYERS - COMBO_SIZE + 1  # 25
            start = args.sweep_start_idx
            n_combos = args.sweep_size if args.sweep_size is not None else (n_combos_total - start)
            n_combos = min(n_combos, n_combos_total - start)
            sweep = [list(range(i, i + COMBO_SIZE)) for i in range(start, start + n_combos)]
            print(f"[layer_sweep] {len(sweep)} combos (from idx {start}): {sweep[0]} ... {sweep[-1]}")

            # backup all weights that might be edited (across all combos)
            all_sweep_layers = sorted({l for c in sweep for l in c})
            weight_names = [f"{hparams.rewrite_module_tmp.format(l)}.weight" for l in all_sweep_layers]
            print(f"[layer_sweep] backing up {len(weight_names)} weight tensors to CPU ...")
            orig_weights = {
                name: nethook.get_parameter(model, name).detach().cpu().clone()
                for name in weight_names
            }

            summary["layer_sweep"] = {}
            if args.eval_grid and not args.skip_pre_eval:
                summary["pre_edit_grid"] = grid_pre

            for combo in sweep:
                combo_name = f"L{combo[0]}-{combo[-1]}"
                print(f"\n===== layer_sweep combo {combo_name}: {combo} =====")
                # restore weights
                with torch.no_grad():
                    for name, w_cpu in orig_weights.items():
                        w = nethook.get_parameter(model, name)
                        w.copy_(w_cpu.to(w.device).to(w.dtype))
                hparams.layers = list(combo)
                # edit
                _apply_memit_once(hparams)
                # post (with combo prefix in suffix)
                combo_post = {}
                for name, taware, mg, bl, st in grid:
                    cfg_g = dict(
                        base_gen_kwargs,
                        max_new_tokens=mg if mg is not None else args.max_new_tokens,
                        block_length=bl if bl is not None else args.block_length,
                        steps=st if st is not None else args.steps,
                    )
                    combo_post[name] = run_eval_pass(
                        model, tokenizer, data, cfg_g, out_dir,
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
            # === Single-edit path ===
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
                model, _ = editor_fn(model, tokenizer, requests, hparams)

            if args.eval_grid:
                grid_post = {}
                for name, taware, mg, bl, st in grid:
                    cfg_g = dict(
                        base_gen_kwargs,
                        max_new_tokens=mg if mg is not None else args.max_new_tokens,
                        block_length=bl if bl is not None else args.block_length,
                        steps=st if st is not None else args.steps,
                    )
                    grid_post[name] = run_eval_pass(
                        model, tokenizer, data, cfg_g, out_dir,
                        suffix=f"_post_{name}", headline_target=headline_target,
                        target_aware_mask=taware,
                    )
                summary["eval_grid"] = {}
                for name, taware, mg, bl, st in grid:
                    entry = {
                        "settings": {
                            "target_aware_mask": taware,
                            "max_new_tokens": mg if mg is not None else args.max_new_tokens,
                            "block_length": bl if bl is not None else args.block_length,
                            "steps": st if st is not None else args.steps,
                        },
                        "post_edit": grid_post[name],
                    }
                    if not args.skip_pre_eval:
                        entry["pre_edit"] = grid_pre[name]
                        entry["delta"] = {k: grid_post[name][k] - grid_pre[name][k] for k in grid_pre[name]}
                    summary["eval_grid"][name] = entry
            else:
                post = run_eval_pass(
                    model, tokenizer, data, base_gen_kwargs, out_dir,
                    suffix="_post", headline_target=headline_target,
                    target_aware_mask=args.target_aware_mask,
                )
                summary["post_edit"] = post
                if pre is not None:
                    summary["pre_edit"] = pre
                    summary["delta"] = {k: post[k] - pre[k] for k in pre}

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
