"""Causal Tracing entry point for AR models.

Supports the original ROME targets (GPT-2 family, GPT-J, GPT-NeoX) plus
LLaMA-arch models (Meta-Llama-3, Qwen2.5, Mistral).

For MDM models (LLaDA, Dream) see experiments/causal_trace_mdm.py.

Shared utilities (find_token_range, trace_with_patch, plot_trace_heatmap, etc.)
live in experiments/causal_trace_common.py.
"""

import argparse
import json
import os
import re

import numpy
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from dsets import KnownsDataset
from experiments.causal_trace_common import (
    calculate_hidden_flow,
    collect_embedding_gaussian,
    collect_embedding_std,
    collect_embedding_tdist,
    load_facts,
    parse_noise_rule,
)
from util import nethook
from util.globals import DATA_DIR


def main():
    parser = argparse.ArgumentParser(description="Causal Tracing — AR models")

    def aa(*args, **kwargs):
        parser.add_argument(*args, **kwargs)

    aa(
        "--model_name",
        default="gpt2-xl",
        choices=[
            "gpt2",
            "gpt2-medium",
            "gpt2-large",
            "gpt2-xl",
            "EleutherAI/gpt-j-6B",
            "EleutherAI/gpt-neox-20b",
            "meta-llama/Meta-Llama-3-8B-Instruct",
            "meta-llama/Meta-Llama-3-8B",
            "meta-llama/Llama-2-7b-hf",
            "Qwen/Qwen2.5-7B-Instruct",
            "Qwen/Qwen2.5-7B",
        ],
    )
    aa("--fact_file", default=None)
    aa("--output_dir", default="results/CausalTrace/{model_name}")
    aa("--noise_level", default="s3", type=parse_noise_rule)
    aa("--replace", default=0, type=int)
    aa(
        "--samples",
        default=10,
        type=int,
        help="Number of corrupted samples per fact (default 10, ROME standard).",
    )
    aa("--limit", default=None, type=int,
       help="Process only the first N facts (sanity testing).")
    aa("--num_shards", default=1, type=int,
       help="Split the dataset across N processes (modulo sharding, "
            "same as causal_trace_mdm.py). σ is computed on the full dataset in "
            "every shard, so results are identical to an unsharded run.")
    aa("--shard_id", default=0, type=int,
       help="This process's shard index in [0, num_shards).")
    args = parser.parse_args()
    assert 0 <= args.shard_id < args.num_shards, "shard_id must be in [0, num_shards)"

    modeldir = f'r{args.replace}_{args.model_name.replace("/", "_")}'
    modeldir = f"n{args.noise_level}_" + modeldir
    output_dir = args.output_dir.format(model_name=modeldir)
    result_dir = f"{output_dir}/cases"
    os.makedirs(result_dir, exist_ok=True)

    # Respect each model's config.json torch_dtype:
    #   - GPT-2 family → fp32 (ROME original behavior, config has no dtype)
    #   - LLaMA-3 / Qwen2.5 / etc. → bf16 (config.json: "torch_dtype": "bfloat16")
    #   - GPT-NeoX-20b → fp16 (config.json: "torch_dtype": "float16")
    torch_dtype = "auto"
    mt = ModelAndTokenizer(args.model_name, torch_dtype=torch_dtype)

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
                mt, [k["subject"] for k in knowns]
            )
            print(f"Using noise_level {noise_level} to match model times {factor}")
        elif noise_level == "m":
            noise_level = collect_embedding_gaussian(mt)
            print("Using multivariate gaussian to match model noise")
        elif noise_level.startswith("t"):
            degrees = float(noise_level[1:])
            noise_level = collect_embedding_tdist(mt, degrees)
        elif noise_level.startswith("u"):
            uniform_noise = True
            noise_level = float(noise_level[1:])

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
                result = calculate_hidden_flow(
                    mt,
                    knowledge["prompt"],
                    knowledge["subject"],
                    samples=args.samples,
                    expect=knowledge["attribute"],
                    kind=kind,
                    noise=noise_level,
                    uniform_noise=uniform_noise,
                    replace=args.replace,
                )
                numpy_result = {k: _to_numpy(v) for k, v in result.items()}
                numpy.savez(filename, **numpy_result)
            else:
                numpy_result = numpy.load(filename, allow_pickle=True)
            if not numpy_result["correct_prediction"]:
                tqdm.write(f"Skipping {knowledge['prompt']}")
                continue


class ModelAndTokenizer:
    """Hold an AR LM and tokenizer, detect layer structure.

    Supports:
      - GPT-2 family (`transformer.h.{N}`)
      - GPT-J (`transformer.h.{N}`)
      - GPT-NeoX (`gpt_neox.layers.{N}`)
      - LLaMA-arch — Meta-Llama-3, Qwen2.5, Mistral (`model.layers.{N}`)
    """

    def __init__(
        self,
        model_name=None,
        model=None,
        tokenizer=None,
        low_cpu_mem_usage=False,
        torch_dtype=None,
    ):
        if tokenizer is None:
            assert model_name is not None
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        if model is None:
            assert model_name is not None
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                low_cpu_mem_usage=low_cpu_mem_usage,
                torch_dtype=torch_dtype,
            )
            nethook.set_requires_grad(False, model)
            model.eval().cuda()
        self.tokenizer = tokenizer
        self.model = model
        self.layer_names = [
            n
            for n, _ in model.named_modules()
            if re.match(
                r"^(transformer\.(h|layers)|gpt_neox\.layers|model\.layers)\.\d+$",
                n,
            )
        ]
        self.num_layers = len(self.layer_names)

    def __repr__(self):
        return (
            f"ModelAndTokenizer(model: {type(self.model).__name__} "
            f"[{self.num_layers} layers], "
            f"tokenizer: {type(self.tokenizer).__name__})"
        )

    def layername(self, num, kind=None):
        m = self.model
        if hasattr(m, "transformer"):
            if kind == "embed":
                return "transformer.wte"
            return f'transformer.h.{num}{"" if kind is None else "." + kind}'
        if hasattr(m, "gpt_neox"):
            if kind == "embed":
                return "gpt_neox.embed_in"
            if kind == "attn":
                kind = "attention"
            return f'gpt_neox.layers.{num}{"" if kind is None else "." + kind}'
        if hasattr(m, "model") and hasattr(m.model, "layers"):
            if kind == "embed":
                return "model.embed_tokens"
            if kind == "attn":
                kind = "self_attn"
            return f'model.layers.{num}{"" if kind is None else "." + kind}'
        raise AssertionError(f"Unknown model structure for {type(m).__name__}")


if __name__ == "__main__":
    main()
