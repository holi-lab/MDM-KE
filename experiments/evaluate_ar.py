"""AR (autoregressive) knowledge-editing evaluation, mirroring evaluate_mdlm.py
on the MDM side but for LLaMA-style models.

The evaluation logic is identical to the MDM version:
  - prompt → model.generate(max_new_tokens=N) (greedy)
  - check whether target_new/target_true appears as a substring of the generated text

Editing uses the original baselines.memit.memit_main.apply_memit_to_model as-is — it
was written for AR models and works on LLaMA-3-8B-Instruct without monkey-patching.
"""

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines.memit import MEMITHyperParams
from baselines.memit.memit_main import apply_memit_to_model
from experiments.utils import _enable_run_logging
from util.globals import DATA_DIR, HPARAMS_DIR, RESULTS_DIR

DEFAULT_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

ALG_DICT = {
    "PRE_EDIT": None,
    "PRE_EDIT_KNOWN": None,
    "MEMIT": apply_memit_to_model,
}
HPARAM_CLASS = {"MEMIT": MEMITHyperParams}
_NOOP_ALGS = {"PRE_EDIT", "PRE_EDIT_KNOWN"}


@torch.no_grad()
def generate_ar(model, tok, prompt: str, max_new_tokens: int) -> tuple[str, str]:
    """AR greedy generation. Returns (clean_text, raw_with_special)."""
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    prompt_len = ids.shape[1]
    out = model.generate(
        ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    new_ids = out[0, prompt_len:].tolist()
    return (
        tok.decode(new_ids, skip_special_tokens=True),
        tok.decode(new_ids, skip_special_tokens=False),
    )


def substring_match(generated: str, target: str) -> bool:
    return target.strip().lower() in generated.strip().lower()


def evaluate_sample(model, tok, sample: dict, max_new_tokens: int, token_aware: bool = False) -> dict:
    """If token_aware=True, per-sample max_new_tokens = max(target_new tokens, target_true tokens).
    Counterpart of LLaDA's target_aware_mask (LLaMA AR version).
    """
    rewrite = sample["requested_rewrite"]
    subject = rewrite["subject"]
    target_new = rewrite["target_new"]["str"]
    target_true = rewrite["target_true"]["str"]

    main_prompt = rewrite["prompt"].format(subject)
    paraphrase_prompts = sample.get("paraphrase_prompts", [])
    neighborhood_prompts = sample.get("neighborhood_prompts", [])

    if token_aware:
        # add_special_tokens=False prevents automatic BOS insertion (for the LLaMA tokenizer).
        n_new = len(tok(" " + target_new.strip(), return_tensors="pt", add_special_tokens=False).input_ids[0])
        n_true = len(tok(" " + target_true.strip(), return_tensors="pt", add_special_tokens=False).input_ids[0])
        max_new_tokens = max(n_new, n_true, 1)

    eff_gen, eff_raw = generate_ar(model, tok, main_prompt, max_new_tokens)
    eff_hit_new = substring_match(eff_gen, target_new)
    eff_hit_true = substring_match(eff_gen, target_true)

    para_pairs = [generate_ar(model, tok, p, max_new_tokens) for p in paraphrase_prompts]
    para_gens = [g for g, _ in para_pairs]
    para_raws = [r for _, r in para_pairs]
    para_hits_new = [substring_match(g, target_new) for g in para_gens]
    para_hits_true = [substring_match(g, target_true) for g in para_gens]

    neigh_pairs = [generate_ar(model, tok, p, max_new_tokens) for p in neighborhood_prompts]
    neigh_gens = [g for g, _ in neigh_pairs]
    neigh_raws = [r for _, r in neigh_pairs]
    neigh_hits = [substring_match(g, target_true) for g in neigh_gens]

    def _rate(hits):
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


def run_eval_pass(model, tok, data, max_new_tokens, out_dir, suffix, headline_target, token_aware: bool = False):
    """Aggregates and reports both targets. See the docstring of the same
    function in evaluate_mdlm.py for details."""
    eff_new, eff_true = [], []
    gen_new, gen_true = [], []
    spec_rates = []
    for sample in tqdm(data, desc=f"Eval{suffix or ' (single)'}"):
        result = evaluate_sample(model, tok, sample, max_new_tokens, token_aware=token_aware)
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


def build_editor_requests(data):
    return [
        {
            "prompt": s["requested_rewrite"]["prompt"],
            "subject": s["requested_rewrite"]["subject"],
            "target_new": s["requested_rewrite"]["target_new"],
        }
        for s in data
    ]


def load_dataset(custom_ds_path, size_limit):
    if custom_ds_path:
        with open(custom_ds_path) as f:
            data = json.load(f)
    else:
        with open(Path(DATA_DIR) / "multi_counterfact.json") as f:
            data = json.load(f)
    if size_limit is not None:
        data = data[:size_limit]
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alg_name", default="PRE_EDIT", choices=list(ALG_DICT.keys()))
    parser.add_argument("--model_name", default=DEFAULT_MODEL)
    parser.add_argument("--hparams_fname", default=None)
    parser.add_argument("--custom_ds_path", default=None)
    parser.add_argument("--dataset_size_limit", type=int, default=None)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--skip_pre_eval", action="store_true")
    parser.add_argument(
        "--no_save_deltas",
        action="store_true",
        help="By default deltas are saved to <run_dir>/deltas.pt. This flag disables that.",
    )
    parser.add_argument(
        "--load_deltas",
        default=None,
        help="Path to a previously saved deltas.pt. If given, skip compute_z and apply them as-is.",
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
            "Sliding-window 4 layer combos sweep across model: [0-3], [1-4], ..., [N-4 .. N-1]. "
            "Model loaded once, pre eval (eval_grid) once, then N × (weight restore + edit + post eval). "
            "Results are nested under summary.layer_sweep[combo_name]. "
            "Use --sweep_start_idx / --sweep_size to split across parallel runs."
        ),
    )
    parser.add_argument(
        "--sweep_size",
        type=int,
        default=None,
        help="Limit number of combos run starting from --sweep_start_idx (sanity). If None, derived from the model's n_layers.",
    )
    parser.add_argument(
        "--sweep_start_idx",
        type=int,
        default=0,
        help="Starting combo index (default 0). For parallel sweep across GPUs.",
    )
    parser.add_argument(
        "--eval_grid",
        action="store_true",
        help=(
            "After a single edit, evaluate pre+post under 3 generation settings: "
            "token_aware (max_new = max(target_new, target_true) per sample), "
            "max_new=16, max_new=32. Mirrors the MDM eval_grid pattern."
        ),
    )
    parser.add_argument(
        "--token_aware",
        action="store_true",
        help=(
            "Single-setting eval at max_new = max(|target_new|, |target_true|) "
            "per sample. AR analog of MDM's --target_aware_mask. Ignored when "
            "--eval_grid is also passed (the grid already includes a "
            "token_aware setting)."
        ),
    )
    args = parser.parse_args()

    is_editor = args.alg_name not in _NOOP_ALGS
    if is_editor and args.alg_name not in HPARAM_CLASS:
        raise NotImplementedError(f"Editor '{args.alg_name}' not wired.")

    # --layer_sweep mode automatically sets --eval_grid + --no_save_deltas
    if args.layer_sweep:
        if not args.eval_grid:
            print("[layer_sweep] auto-enabling --eval_grid")
            args.eval_grid = True
        if not args.no_save_deltas:
            print("[layer_sweep] auto-enabling --no_save_deltas")
            args.no_save_deltas = True

    headline_target = "target_true" if args.alg_name == "PRE_EDIT_KNOWN" else "target_new"

    torch.manual_seed(args.seed)
    out_dir = Path(RESULTS_DIR) / "AR" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    _enable_run_logging(out_dir)

    print(f"[{args.alg_name}] Loading {args.model_name} ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    tok = AutoTokenizer.from_pretrained(args.model_name)
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    data = load_dataset(args.custom_ds_path, args.dataset_size_limit)
    print(f"Loaded {len(data)} samples")

    summary = {
        "alg_name": args.alg_name,
        "headline_target": headline_target,
        "model_name": args.model_name,
        "n_samples": len(data),
        "max_new_tokens": args.max_new_tokens,
    }

    if not is_editor:
        agg = run_eval_pass(
            model, tok, data, args.max_new_tokens, out_dir, suffix="", headline_target=headline_target
        )
        summary.update(agg)
    else:
        # When eval_grid is on, grid_pre measures every setting separately, so this
        # single pre eval would be redundant and wastefully run with default args
        # (max_new_tokens=32). Skip.
        pre = None
        if not args.skip_pre_eval and not args.eval_grid:
            pre = run_eval_pass(
                model, tok, data, args.max_new_tokens, out_dir, suffix="_pre",
                headline_target=headline_target, token_aware=args.token_aware,
            )

        hparams_fname = args.hparams_fname or f"{args.model_name.split('/')[-1]}.json"
        hparams_path = Path(HPARAMS_DIR) / args.alg_name / hparams_fname
        hparams = HPARAM_CLASS[args.alg_name].from_json(str(hparams_path))
        summary["hparams_path"] = str(hparams_path)
        print(f"[{args.alg_name}] loaded hparams from {hparams_path}")

        # eval_grid: pre measurement for each grid setting (before the edit).
        # name, max_new_tokens (None → token_aware), token_aware
        grid = [
            ("token_aware", None, True),
            ("16",          16,   False),
        ]
        grid_pre = {}
        if args.eval_grid and not args.skip_pre_eval:
            for name, mn, taware in grid:
                grid_pre[name] = run_eval_pass(
                    model, tok, data,
                    mn if mn is not None else args.max_new_tokens,
                    out_dir, suffix=f"_pre_{name}",
                    headline_target=headline_target, token_aware=taware,
                )

        # --layers override (for fixed-layer experiments)
        if args.layers is not None:
            layers_override = [int(x) for x in args.layers.split(",")]
            print(f"[{args.alg_name}] override layers: {hparams.layers} -> {layers_override}")
            hparams.layers = layers_override
            summary.setdefault("overrides", {})["layers"] = layers_override
        if args.fact_token is not None:
            print(f"[{args.alg_name}] override fact_token: {hparams.fact_token} -> {args.fact_token}")
            hparams.fact_token = args.fact_token
            summary.setdefault("overrides", {})["fact_token"] = args.fact_token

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
                deltas = _memit_mod.execute_memit(model, tok, requests, hparams_local)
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
            # Sliding-window combos, size=4, derived from model n_layers
            COMBO_SIZE = 4
            n_layers = model.config.num_hidden_layers
            n_combos_total = n_layers - COMBO_SIZE + 1
            start = args.sweep_start_idx
            if start < 0 or start >= n_combos_total:
                raise ValueError(f"--sweep_start_idx={start} out of range [0, {n_combos_total})")
            n_combos = args.sweep_size if args.sweep_size is not None else (n_combos_total - start)
            n_combos = min(n_combos, n_combos_total - start)
            sweep = [list(range(i, i + COMBO_SIZE)) for i in range(start, start + n_combos)]
            print(f"[layer_sweep] {len(sweep)} combos (from idx {start}): {sweep[0]} ... {sweep[-1]}")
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
                with torch.no_grad():
                    for name, w_cpu in orig_weights.items():
                        w = nethook.get_parameter(model, name)
                        w.copy_(w_cpu.to(w.device).to(w.dtype))
                hparams.layers = list(combo)
                _apply_memit_once(hparams)
                combo_post = {}
                for name, mn, taware in grid:
                    combo_post[name] = run_eval_pass(
                        model, tok, data,
                        mn if mn is not None else args.max_new_tokens,
                        out_dir, suffix=f"_post_{combo_name}_{name}",
                        headline_target=headline_target, token_aware=taware,
                    )
                entry = {"layers": list(combo), "post": combo_post}
                if not args.skip_pre_eval and args.eval_grid:
                    entry["delta"] = {
                        n: {k: combo_post[n][k] - grid_pre[n][k] for k in grid_pre[n]}
                        for n in combo_post
                    }
                summary["layer_sweep"][combo_name] = entry
        else:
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
                model, _ = editor_fn(model, tok, requests, hparams)

            if args.eval_grid:
                grid_post = {}
                for name, mn, taware in grid:
                    grid_post[name] = run_eval_pass(
                        model, tok, data,
                        mn if mn is not None else args.max_new_tokens,
                        out_dir, suffix=f"_post_{name}",
                        headline_target=headline_target, token_aware=taware,
                    )
                summary["eval_grid"] = {}
                for name, mn, taware in grid:
                    entry = {
                        "settings": {
                            "token_aware": taware,
                            "max_new_tokens": mn if mn is not None else args.max_new_tokens,
                        },
                        "post_edit": grid_post[name],
                    }
                    if not args.skip_pre_eval:
                        entry["pre_edit"] = grid_pre[name]
                        entry["delta"] = {k: grid_post[name][k] - grid_pre[name][k] for k in grid_pre[name]}
                    summary["eval_grid"][name] = entry
            else:
                post = run_eval_pass(
                    model, tok, data, args.max_new_tokens, out_dir, suffix="_post",
                    headline_target=headline_target, token_aware=args.token_aware,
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
