"""Collect mom2 covariance stats for LLaDA-8B using the standard rome layer_stats.

The upstream main() in baselines/rome/layer_stats.py hard-codes the LLaMA
module path (`model.layers.{i}.mlp.down_proj`). LLaDA uses
`model.transformer.blocks.{i}.ff_out`, so we call layer_stats directly.

File path: STATS_DIR/LLaDA-8B-Instruct/wikipedia_stats/<layer_name>_float32_mom2_<size>.npz

Usage:
    CUDA_VISIBLE_DEVICES=0 uv run python -m scripts.collect_llada_stats \\
        --layers 0,5,10,15,20,25,30 --sample_size 100000
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines.rome.layer_stats import layer_stats
from util.globals import STATS_DIR
from util.nethook import set_requires_grad

MODEL_NAME = "GSAI-ML/LLaDA-8B-Instruct"
MODULE_TMP = "model.transformer.blocks.{}.ff_out"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name", default=MODEL_NAME,
        help="HF id (reusable for variants with the same architecture as LLaDA-8B). "
             "The cache-key basename is the id's rsplit('/')[-1] — load with the same id when editing.",
    )
    parser.add_argument(
        "--layers",
        required=True,
        type=lambda s: list(map(int, s.split(","))),
        help="Comma-separated layer indices (e.g. 0,5,10).",
    )
    parser.add_argument("--sample_size", type=int, default=100000)
    parser.add_argument("--precision", default="float32")
    parser.add_argument("--dataset", default="wikipedia")
    parser.add_argument("--batch_tokens", type=int, default=None)
    args = parser.parse_args()

    print(f"Loading {args.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()
    set_requires_grad(False, model)

    # LLaDA's forward doesn't accept `position_ids`, but layer_stats' dataloader
    # produces batches that include it. Drop the unsupported kwarg before forward.
    _orig_forward = model.forward

    def _patched_forward(*args, **kwargs):
        kwargs.pop("position_ids", None)
        return _orig_forward(*args, **kwargs)

    model.forward = _patched_forward

    for layer_num in args.layers:
        layer_name = MODULE_TMP.format(layer_num)
        print(f"\n=== Collecting stats: layer {layer_num} ({layer_name}) ===")
        layer_stats(
            model,
            tokenizer,
            layer_name,
            STATS_DIR,
            args.dataset,
            ["mom2"],
            sample_size=args.sample_size,
            precision=args.precision,
            batch_tokens=args.batch_tokens,
            download=0,
        )


if __name__ == "__main__":
    main()
