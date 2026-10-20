"""Pre-compute Dream-7B mom2 covariance stats for MEMIT's get_cov().

Mirrors scripts/collect_llada_stats.py, adapted for Dream:
  - Vendored class: mdlm.dream.DreamModel (not AutoModelForCausalLM)
  - LLaMA-style module path "model.layers.{}.mlp.down_proj"

CRITICAL CACHE-KEY ALIGNMENT
============================
MEMIT will later call (via baselines/memit/memit_main.py:get_cov):

    layer_stats(model, tok,
        layer_name=hparams.rewrite_module_tmp.format(L),  # "model.layers.{L}.mlp.down_proj"
        stats_dir=STATS_DIR,
        ds_name=hparams.mom2_dataset,                     # "wikipedia"
        to_collect=["mom2"],
        sample_size=hparams.mom2_n_samples,               # 100000
        precision=hparams.mom2_dtype,                     # "float32"
    )

The cache filename is built inside layer_stats (baselines/rome/layer_stats.py:180):
    STATS_DIR/{model_name}/{ds_name}_stats/{layer_name}_{precision}_{stats}_{size_suffix}.npz

When `model_name` is not passed, layer_stats falls back to
`model.config._name_or_path.rsplit("/")[-1]`, which equals "Dream-v0-Instruct-7B"
for our HF path "Dream-org/Dream-v0-Instruct-7B".

This pre-compute MUST use identical values for the keying tuple
(layer_name, ds_name, to_collect, sample_size, precision, model_name) — otherwise
MEMIT won't find the cache and will recompute on first edit.

USAGE
=====
One process per GPU, disjoint layer subsets:
    CUDA_VISIBLE_DEVICES=2 uv run python -m scripts.collect_dream_stats --layers 3,4,5
    CUDA_VISIBLE_DEVICES=3 uv run python -m scripts.collect_dream_stats --layers 6,7,8
    CUDA_VISIBLE_DEVICES=4 uv run python -m scripts.collect_dream_stats --layers 9,10,11
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from baselines.rome.layer_stats import layer_stats
from mdlm.dream import DreamModel
from util.globals import STATS_DIR
from util.nethook import get_module, set_requires_grad

MODEL_HF_PATH = "Dream-org/Dream-v0-Instruct-7B"
MODEL_BASENAME = "Dream-v0-Instruct-7B"  # = MODEL_HF_PATH.rsplit("/")[-1]
MODULE_TMP = "model.layers.{}.mlp.down_proj"
N_LAYERS = 28  # Dream-v0-Instruct-7B (verified at smoke test)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--layers",
        required=True,
        type=lambda s: list(map(int, s.split(","))),
        help="Comma-separated layer indices (e.g. '3,4,5'). Must be in [0, 28).",
    )
    parser.add_argument(
        "--sample_size", type=int, default=100000,
        help="MUST match hparams.mom2_n_samples (default 100000).",
    )
    parser.add_argument(
        "--precision", default="float32",
        choices=["float32", "float64", "float16"],
        help="MUST match hparams.mom2_dtype (default 'float32').",
    )
    parser.add_argument(
        "--dataset", default="wikipedia",
        help="MUST match hparams.mom2_dataset (default 'wikipedia').",
    )
    parser.add_argument(
        "--batch_tokens", type=int, default=None,
        help="Override per-batch token budget (default: derived from capped npos=4096).",
    )
    args = parser.parse_args()

    # ── Validate layer indices ──────────────────────────────────────────────
    for L in args.layers:
        if not (0 <= L < N_LAYERS):
            raise ValueError(f"Dream has {N_LAYERS} layers (0..{N_LAYERS-1}); got L={L}")

    # ── Load model + tokenizer ──────────────────────────────────────────────
    print(f"Loading {MODEL_HF_PATH} (bfloat16) ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_HF_PATH, trust_remote_code=True)
    model = DreamModel.from_pretrained(
        MODEL_HF_PATH, torch_dtype=torch.bfloat16,
    ).eval()
    # CUDA_VISIBLE_DEVICES already isolates a single physical GPU as cuda:0.
    model = model.cuda()
    set_requires_grad(False, model)
    print(
        f"Loaded. hidden={model.config.hidden_size} "
        f"intermediate={model.config.intermediate_size} "
        f"layers={model.config.num_hidden_layers} "
        f"_name_or_path={model.config._name_or_path!r}"
    )
    # Defensive: confirm rsplit logic for model_name matches what we'll pass explicitly.
    derived = model.config._name_or_path.rsplit("/")[-1]
    assert derived == MODEL_BASENAME, (
        f"Cache-key drift risk: model.config._name_or_path.rsplit('/')[-1]={derived!r} "
        f"vs MODEL_BASENAME={MODEL_BASENAME!r}. Update MODEL_BASENAME to match."
    )

    # ── Sanity: layers exist on model (fail fast on typos) + cache pre-check ─
    stats_dir_for_dream = Path(STATS_DIR) / MODEL_BASENAME / f"{args.dataset}_stats"
    for L in args.layers:
        layer_name = MODULE_TMP.format(L)
        _ = get_module(model, layer_name)  # raises LookupError if path mismatch
        cache_file = stats_dir_for_dream / (
            f"{layer_name}_{args.precision}_mom2_{args.sample_size}.npz"
        )
        if cache_file.exists():
            print(
                f"[skip-existing] L={L}: {cache_file} already exists; "
                "layer_stats will load from cache. Delete to force recompute."
            )

    # ── Compute, one layer at a time (single shared model in GPU memory) ────
    for L in args.layers:
        layer_name = MODULE_TMP.format(L)
        print(f"\n=========== Stats for L={L} ({layer_name}) ===========")
        layer_stats(
            model,
            tokenizer,
            layer_name,
            STATS_DIR,
            args.dataset,
            ["mom2"],
            model_name=MODEL_BASENAME,   # explicit: prevents any path-derivation drift
            sample_size=args.sample_size,
            precision=args.precision,
            batch_tokens=args.batch_tokens,
        )
        print(f"=========== Done L={L} ===========")


if __name__ == "__main__":
    main()
