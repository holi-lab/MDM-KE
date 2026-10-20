# Knowledge Editing for Masked Diffusion Language Models

Code for the EMNLP 2026 paper [Knowledge Editing for Masked Diffusion Language Models](https://aclanthology.org/2026.emnlp-main.1603/).

We study whether locate-then-edit knowledge editing (MEMIT) carries over from autoregressive models to masked diffusion models (MDMs). The edit location transfers, but multi-token edits degrade much more in MDMs, because generation passes through partially unmasked states the edit was never fitted on. Fitting the edit on those intermediate states as well (the *intermediate-state correction*) recovers most of the loss.

With this repository you can:

- run causal tracing on LLaMA-3 / LLaDA and Qwen2.5 / Dream,
- edit the two MDMs with MEMIT adapted to masked prediction (MEMIT†), with or without the correction,
- edit the two autoregressive models with MEMIT as the matched baseline,
- sweep edit layers and token positions,
- re-evaluate an edit under different decoding strategies,
- swap in AlphaEdit† as the editor.

## Setup

You need Python 3.10+ and one GPU that fits a 7–8B model in `bfloat16`.

```bash
uv sync && source .venv/bin/activate
```

or

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

Run all commands from the repository root. Models are downloaded from the Hugging Face Hub on first use: `meta-llama/Meta-Llama-3-8B-Instruct`, `GSAI-ML/LLaDA-8B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `Dream-org/Dream-v0-Instruct-7B`.

Statistics and results are written to `stats/` and `results/`. To put them elsewhere, edit `globals.yml` or set `MDMKE_STATS_DIR` / `MDMKE_RESULTS_DIR`.

## Data

`data/kamel/` holds the multi-token editing sets: 200 facts for each target length N = 1, 2, 3, 4, built from [KAMEL](https://github.com/JanKalo/KAMEL). Files ending in `_intersect_para.json` are for LLaMA-3 / LLaDA and files ending in `_qwendream_para.json` are for Qwen2.5 / Dream; in each, the object is exactly N tokens under both tokenizers of the pair. `scripts/build_kamel_mcf.py` shows how they were built.

`data/mcf_random_500_seed42.json` is the 500-fact CounterFact subset used for the layer and token-position sweeps. The full CounterFact file and the known-facts file for causal tracing are downloaded automatically.

## Before editing: covariance statistics

MEMIT needs input statistics for every layer it edits. Compute them once per model:

```bash
python -m scripts.collect_llada_stats --layers 4,5,6,7
```

```bash
python -m scripts.collect_dream_stats --layers 4,5,6,7
```

```bash
python -m baselines.rome.layer_stats --model_name meta-llama/Meta-Llama-3-8B-Instruct --layers 1,2,3,4 --download 0
```

```bash
python -m baselines.rome.layer_stats --model_name Qwen/Qwen2.5-7B-Instruct --layers 7,8,9,10 --download 0
```

## Editing

Each run edits all facts in the dataset at once, generates from the edited model, and writes efficacy, generalization, and specificity to `results/<MDLM|AR>/<run_name>/summary.json`. Set `N` to the target length you want.

**MEMIT† on an MDM.** `--use_mdm_compute_z` runs MEMIT on the masked input (the prompt followed by one mask per target token).

```bash
N=3; python -m experiments.evaluate_mdlm --alg_name MEMIT --use_mdm_compute_z --target_aware_mask --skip_pre_eval --custom_ds_path data/kamel/kamel_${N}tok_mcf_200_seed42_intersect_para.json --run_name llada_memit_${N}tok
```

```bash
N=3; python -m experiments.evaluate_dream --alg_name MEMIT --use_mdm_compute_z --target_aware_mask --skip_pre_eval --custom_ds_path data/kamel/kamel_${N}tok_mcf_200_seed42_qwendream_para.json --run_name dream_memit_${N}tok
```

**With the intermediate-state correction.** `--use_aug_compute_z` also fits the edit on partially unmasked target states: each step reveals k of the N target tokens at random positions and fits the positions that remain masked, with k cycling through 0 to N−1. It uses a larger optimization budget, given by the extra flags below.

```bash
N=3; python -m experiments.evaluate_mdlm --alg_name MEMIT --use_aug_compute_z --v_num_grad_steps 100 --target_aware_mask --skip_pre_eval --custom_ds_path data/kamel/kamel_${N}tok_mcf_200_seed42_intersect_para.json --run_name llada_corr_${N}tok
```

```bash
N=3; python -m experiments.evaluate_dream --alg_name MEMIT --use_aug_compute_z --v_num_grad_steps 50 --clamp_norm_factor 4.0 --target_aware_mask --skip_pre_eval --custom_ds_path data/kamel/kamel_${N}tok_mcf_200_seed42_qwendream_para.json --run_name dream_corr_${N}tok
```

**MEMIT on the autoregressive counterparts.**

```bash
N=3; python -m experiments.evaluate_ar --alg_name MEMIT --token_aware --skip_pre_eval --custom_ds_path data/kamel/kamel_${N}tok_mcf_200_seed42_intersect_para.json --run_name llama_memit_${N}tok
```

```bash
N=3; python -m experiments.evaluate_ar --alg_name MEMIT --model_name Qwen/Qwen2.5-7B-Instruct --token_aware --skip_pre_eval --custom_ds_path data/kamel/kamel_${N}tok_mcf_200_seed42_qwendream_para.json --run_name qwen_memit_${N}tok
```

`--target_aware_mask` (MDMs) and `--token_aware` (autoregressive models) generate exactly as many tokens as the target has, which is the protocol used in the paper.

**Different decoding strategies.** Every run saves its weight update as `deltas.pt`. Load it with `--load_deltas` to evaluate the same edit under another decoding rule without re-optimizing:

```bash
python -m experiments.evaluate_mdlm --alg_name MEMIT --target_aware_mask --skip_pre_eval --custom_ds_path data/kamel/kamel_3tok_mcf_200_seed42_intersect_para.json --load_deltas results/MDLM/llada_corr_3tok/deltas.pt --remask_strategy entropy --run_name llada_corr_3tok_entropy
```

`--remask_strategy` takes `confidence`, `margin`, `entropy`, `random`, or `l2r`. `--transfer_schedule 2,1` unmasks several positions per step (here two, then one).

**AlphaEdit†.** Compute the null-space projectors once and point `MDLM_ALPHAEDIT_P_DIR` at them:

```bash
python -m scripts.compute_nullspace_P --model llada
```

```bash
N=3; MDLM_ALPHAEDIT_P_DIR=stats/LLaDA-8B-Instruct/nullspace_P python -m experiments.evaluate_mdlm --alg_name MEMIT --use_aug_compute_z --v_num_grad_steps 100 --target_aware_mask --skip_pre_eval --custom_ds_path data/kamel/kamel_${N}tok_mcf_200_seed42_intersect_para.json --run_name llada_alphaedit_corr_${N}tok
```

For Dream, use `experiments.evaluate_dream`, `--model dream`, and `stats/Dream-v0-Instruct-7B/nullspace_P`.

## Where to edit

The edited layers default to the ones used in the paper (LLaMA-3: 1–4, LLaDA: 4–7, Qwen2.5: 7–10, Dream: 4–7) and can be changed with `--layers`.

To sweep every 4-layer window, add `--layer_sweep`. This needs the covariance statistics of all layers.

```bash
python -m experiments.evaluate_mdlm --alg_name MEMIT --use_mdm_compute_z --custom_ds_path data/mcf_random_500_seed42.json --layer_sweep --run_name llada_layer_sweep
```

`evaluate_dream` and `evaluate_ar` take the same flag. To edit at a different token position, add `--fact_token` with `subject_first`, `subject_last` (the default), `subject_first_after_last`, or `last`.

## Causal tracing

```bash
python -m experiments.causal_trace --model_name meta-llama/Meta-Llama-3-8B-Instruct
```

```bash
python -m experiments.causal_trace --model_name Qwen/Qwen2.5-7B-Instruct
```

```bash
python -m experiments.causal_trace_mdm --model_name GSAI-ML/LLaDA-8B-Instruct --model_arch llada1
```

```bash
python -m experiments.causal_trace_mdm --model_name Dream-org/Dream-v0-Instruct-7B --model_arch dream
```

Results go to `results/CausalTrace/`. After all four have finished, draw the combined figure:

```bash
python -m experiments.plot_paper_causal_trace --output results/CausalTrace/causal_tracing.png
```

## Code map

- `experiments/` — the entry points used above.
- `mdlm/` — the MDM side of editing: `compute_z_mdm.py` (MEMIT†), `compute_z_mdm_aug.py` (the correction), `execute_memit_mdm.py` (keys, residuals, and the weight update), and the LLaDA and Dream model wrappers.
- `baselines/`, `dsets/`, `util/` — MEMIT and ROME code from the original releases.
- `hparams/` — editor hyperparameters per model.
- `scripts/` — statistics, null-space projectors, and KAMEL set construction.

## Citation

```bibtex
@inproceedings{park-jo-2026-knowledge,
    title = "Knowledge Editing for Masked Diffusion Language Models",
    author = "Park, Haewon  and
      Jo, Yohan",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.1603/",
    doi = "10.18653/2026.emnlp-main.1603",
    pages = "36452--36476",
}
```

## Acknowledgments

This code builds on [MEMIT](https://github.com/kmeng01/memit), [ROME](https://github.com/kmeng01/rome), [AlphaEdit](https://github.com/jianghoucheng/AlphaEdit), and [SUIT](https://github.com/holi-lab/SUIT). The model code in `mdlm/dream/` is from the official [Dream](https://github.com/DreamLM/Dream) release (Apache-2.0). The editing sets are derived from [KAMEL](https://github.com/JanKalo/KAMEL) and CounterFact.
