"""
Build KAMEL N-tok MCF-schema datasets for multi-token MEMIT edit eval.

Spec (Phase B):
- N=1..5, 200 samples per N, random sample with seed=42
- target_new: same-relation + N-tok matched swap (token count verified in target subject's prompt context)
- neighborhood_prompts: N-strict — clozes of other subjects with the same (relation, target_true) (max 10, min 3)
- paraphrase / attribute / generation_prompts: empty lists
- requested_rewrite.prompt: the cloze with [S] → {} placeholder

Input:  raw KAMEL release, expected under data/KAMEL/
Output: data/kamel/kamel_{N}tok_mcf_<n_samples>_seed<seed>.json
"""

import argparse
import json
import os
import random
from collections import defaultdict

from transformers import AutoTokenizer

MODEL_PATH = "GSAI-ML/LLaDA-8B-Base"
LLAMA_PATH = "meta-llama/Meta-Llama-3-8B-Instruct"
DATA_DIR = "data/KAMEL"      # raw KAMEL release (one folder per relation, e.g. data/KAMEL/P17/train.jsonl)
OUTPUT_DIR = "data/kamel"    # curated editing sets

CLOZE_TEMPLATES = {
    "P17":    "The country that [S] is located in is",
    "P19":    "The city [S] was born in is",
    "P20":    "The city [S] died in is",
    "P22":    "The name of the father of [S] is",
    "P25":    "The name of the mother of [S] is",
    "P30":    "The continent [S] is located in is",
    "P59":    "The constellation of [S] is",
    "P105":   "The taxon rank of [S] is",
    "P141":   "The IUCN conservation status of [S] is",
    "P159":   "The city [S] is headquartered in is",
    "P171":   "The parent taxon of [S] is",
    "P179":   "The series [S] is a part of is",
    "P183":   "The country [S] is endemic to is",
    "P413":   "The position [S] plays is",
    "P427":   "The taxonomic type of [S] is",
    "P467":   "The legislature that passed [S] is",
    "P610":   "The highest point of [S] is",
    "P647":   "The team [S] was drafted by is",
    "P708":   "The diocese [S] belongs to is",
    "P765":   "The surface [S] is played on is",
    "P1408":  "[S] is licensed to broadcast to",
    "P3450":  "The competition [S] is a season of is",
    "P3764":  "The pole sitter of [S] is",
    "P4647":  "The venue [S] was first performed at is",
    "P4743":  "The animal breed of [S] is",
    "P4884":  "The court [S] was decided in is",
    "P5353":  "The school district of [S] is",
    "P7153":  "The significant city associated with [S] is",
    "P7959":  "The historic county of [S] is",
    "P123":   "The publisher of [S] is a company called",
    "P449":   "[S] was originally aired on a network called",
    "P118":   "[S] plays in a league called",
    "P495":   "[S] originates from the country of",
    "P407":   "The language used to write [S] is",
    "P57":    "The name of the director of [S] is",
    "P344":   "The name of the director of photography of [S] is",
    "P272":   "The production company of [S] is a company called",
    "P115":   "The home venue of [S] is a venue called",
    "P3018":  "[S] is located in a protected area called",
    "P4552":  "[S] belongs to a mountain range called",
    "P412":   "The voice type of [S] is",
    "P86":    "The name of the composer of [S] is",
    "P749":   "The parent organization of [S] is",
    "P53":    "[S] belongs to the family of",
    "P1435":  "The heritage designation of [S] is",
    "P541":   "The office contested in [S] is",
    "P50":    "The author of [S] is",
    "P664":   "The organizer of [S] is an organization called",
    "P176":   "[S] is produced by a manufacturer called",
    "P172":   "The ethnic group of [S] is",
    "P97":    "The noble title of [S] is",
    "P6886":  "The language [S] writes in is",
    "P113":   "The airline hub of [S] is an airport called",
    "P1877":  "The name of the original author whose work [S] is based on is",
}

# Hand-crafted paraphrases for generalization evaluation.
# Style: structural reorder + strong target cue (meaning preservation > naturalness).
# 1 paraphrase per relation.
PARAPHRASE_TEMPLATES = {
    "P17":    "[S] is located in the country of",
    "P19":    "[S] was born in the city of",
    "P20":    "[S] died in the city of",
    "P22":    "The father of [S] is named",
    "P25":    "The mother of [S] is named",
    "P30":    "[S] is located on the continent of",
    "P59":    "[S] is in the constellation of",
    "P105":   "[S] has a taxon rank of",
    "P141":   "[S] has an IUCN conservation status of",
    "P159":   "[S] is headquartered in the city of",
    "P171":   "[S] has a parent taxon of",
    "P179":   "[S] is part of the series called",
    "P183":   "[S] is endemic to the country of",
    "P413":   "[S] plays the position of",
    "P427":   "[S] has a taxonomic type of",
    "P467":   "[S] was passed by",
    "P610":   "[S]'s highest point is called",
    "P647":   "[S] was drafted by",
    "P708":   "[S] belongs to the diocese of",
    "P765":   "[S] is played on a surface of",
    "P1408":  "[S] is licensed for broadcast in",
    "P3450":  "[S] is a season of",
    "P3764":  "[S]'s pole sitter is",
    "P4647":  "[S] was first performed at",
    "P4743":  "[S]'s animal breed is",
    "P4884":  "[S] was decided in the court of",
    "P5353":  "[S] is in the school district of",
    "P7153":  "The significant city for [S] is",
    "P7959":  "[S] is in the historic county of",
    "P123":   "[S] was published by a company called",
    "P449":   "[S] first aired on a network called",
    "P118":   "[S] competes in a league called",
    "P495":   "[S] comes from the country of",
    "P407":   "[S] is written in the language of",
    "P57":    "[S] was directed by",
    "P344":   "[S]'s director of photography is",
    "P272":   "[S] was produced by a company called",
    "P115":   "[S]'s home venue is a venue called",
    "P3018":  "[S] is found in a protected area called",
    "P4552":  "[S] is part of a mountain range called",
    "P412":   "[S]'s voice type is",
    "P86":    "[S] was composed by",
    "P749":   "[S]'s parent organization is",
    "P53":    "[S] is part of the family of",
    "P1435":  "[S]'s heritage designation is",
    "P541":   "[S] was an election for the office of",
    "P50":    "[S] was written by",
    "P664":   "[S] is organized by an organization called",
    "P176":   "[S] is made by a manufacturer called",
    "P172":   "[S]'s ethnic group is",
    "P97":    "[S]'s noble title is",
    "P6886":  "[S] writes in the language of",
    "P113":   "[S]'s airline hub is an airport called",
    "P1877":  "[S] is based on the work of an author named",
}

DEFAULT_SEED = 42
DEFAULT_N_SAMPLES = 200
DEFAULT_NEIGH_MIN = 3
DEFAULT_NEIGH_CAP = 10


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, nargs="+", default=[1, 2, 3, 4, 5],
                   help="Which N values to build (default: 1 2 3 4 5)")
    p.add_argument("--samples", type=int, default=DEFAULT_N_SAMPLES,
                   help="Sample count per N (default 200)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--neigh-min", type=int, default=DEFAULT_NEIGH_MIN,
                   help="Minimum neighborhood subjects required (default 3)")
    p.add_argument("--neigh-cap", type=int, default=DEFAULT_NEIGH_CAP,
                   help="Max neighborhood per sample (default 10)")
    p.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    p.add_argument("--intersect-llama", action="store_true",
                   help="Require obj to be exactly N tokens in BOTH LLaDA AND LLaMA tokenizers (and target_new too)")
    p.add_argument("--primary-model", type=str, default=MODEL_PATH,
                   help=f"HF path for the primary tokenizer (default: {MODEL_PATH}). "
                        f"Use Qwen/Qwen2.5-7B-Instruct to build Qwen/Dream-shared dataset.")
    p.add_argument("--suffix", type=str, default="",
                   help="Optional filename suffix (e.g. '_intersect')")
    return p.parse_args()


def n_tokens_of_obj_in_prompt(tok, prompt_str, obj_str):
    """Count LLaDA tokenizer tokens for obj when appended to prompt as ' obj'.
    Matches _create_kamel_n_tok_input.py logic."""
    prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
    full_ids = tok.encode(prompt_str + " " + obj_str, add_special_tokens=False)
    return len(full_ids) - len(prompt_ids)


def collect_n_tok_candidates(tok, n, tok2=None):
    """For each relation, return list of {subject, target_true, original_index}
    where obj is exactly N tokens in its own prompt context.
    If tok2 is provided, also require N tokens in tok2 (intersection)."""
    rel_data = defaultdict(list)
    for pid, template in CLOZE_TEMPLATES.items():
        train_path = os.path.join(DATA_DIR, pid, "train.jsonl")
        if not os.path.exists(train_path):
            continue
        with open(train_path, "r") as f:
            for line in f:
                data = json.loads(line)
                if len(data["obj_label"]) > 1:
                    continue
                obj = data["obj_label"][0] if data["obj_label"] else ""
                if isinstance(obj, dict):
                    obj = obj.get("chosen", obj.get("rdf", ""))
                if not obj or not isinstance(obj, str):
                    continue
                prompt_str = template.replace("[S]", data["sub_label"])
                if n_tokens_of_obj_in_prompt(tok, prompt_str, obj) != n:
                    continue
                if tok2 is not None and n_tokens_of_obj_in_prompt(tok2, prompt_str, obj) != n:
                    continue
                idx = data["index"][0] if isinstance(data["index"], list) else data["index"]
                rel_data[pid].append({
                    "subject": data["sub_label"],
                    "target_true": obj,
                    "original_index": idx,
                })
    return rel_data


def build_per_n(tok, n, n_samples, seed, neigh_min, neigh_cap, tok2=None):
    rng = random.Random(seed + n)  # different seed offset per N for independence

    rel_data = collect_n_tok_candidates(tok, n, tok2=tok2)

    candidates = []
    for pid, items in rel_data.items():
        # group by target_true → matched swap pool + neighborhood pool
        by_obj = defaultdict(list)
        for it in items:
            by_obj[it["target_true"]].append(it)
        distinct_objs = list(by_obj.keys())
        if len(distinct_objs) < 2:
            continue

        prompt_format = CLOZE_TEMPLATES[pid].replace("[S]", "{}")
        paraphrase_format = PARAPHRASE_TEMPLATES.get(pid, "").replace("[S]", "{}") if pid in PARAPHRASE_TEMPLATES else None

        for it in items:
            # neighborhood: same (pid, target_true), other subjects
            neigh_subs = [o["subject"] for o in by_obj[it["target_true"]]
                          if o["subject"] != it["subject"]]
            if len(neigh_subs) < neigh_min:
                continue
            other_target_pool = [o for o in distinct_objs if o != it["target_true"]]
            if not other_target_pool:
                continue

            candidates.append({
                "pid": pid,
                "prompt_format": prompt_format,
                "paraphrase_format": paraphrase_format,
                "subject": it["subject"],
                "target_true": it["target_true"],
                "neigh_subs": neigh_subs,
                "other_target_pool": other_target_pool,
                "original_index": it["original_index"],
            })

    print(f"[N={n}] qualified candidates (≥{neigh_min} neigh + ≥2 swap pool): {len(candidates)}")

    if len(candidates) < n_samples:
        print(f"[N={n}] WARN: only {len(candidates)} candidates; will produce all available")
        sampled = candidates
    else:
        sampled = rng.sample(candidates, n_samples)

    out = []
    skipped = 0
    for case_id, c in enumerate(sampled):
        # target_new: pick from other_target_pool, verify token count = N in this prompt context
        attempted = list(c["other_target_pool"])
        rng.shuffle(attempted)
        target_new = None
        prompt_str = c["prompt_format"].format(c["subject"])
        for cand in attempted:
            if n_tokens_of_obj_in_prompt(tok, prompt_str, cand) != n:
                continue
            if tok2 is not None and n_tokens_of_obj_in_prompt(tok2, prompt_str, cand) != n:
                continue
            target_new = cand
            break
        if target_new is None:
            skipped += 1
            continue

        # neighborhood prompts: shuffle + cap
        neigh_subs = list(c["neigh_subs"])
        rng.shuffle(neigh_subs)
        neigh_subs = neigh_subs[:neigh_cap]
        neigh_prompts = [c["prompt_format"].format(sub) for sub in neigh_subs]

        # paraphrase_prompts: 1 per sample if PARAPHRASE_TEMPLATES has this relation
        paraphrase_prompts = []
        if c.get("paraphrase_format"):
            paraphrase_prompts.append(c["paraphrase_format"].format(c["subject"]))

        out.append({
            "case_id": case_id,
            "pararel_idx": c["original_index"],
            "requested_rewrite": {
                "prompt": c["prompt_format"],
                "relation_id": c["pid"],
                "target_new": {"str": target_new, "id": None},
                "target_true": {"str": c["target_true"], "id": None},
                "subject": c["subject"],
            },
            "paraphrase_prompts": paraphrase_prompts,
            "neighborhood_prompts": neigh_prompts,
            "attribute_prompts": [],
            "generation_prompts": [],
        })

    if skipped:
        print(f"[N={n}] WARN: skipped {skipped} due to no token-matched target_new")

    return out


def main():
    args = parse_args()
    print(f"Primary tokenizer: {args.primary_model}")
    tok = AutoTokenizer.from_pretrained(args.primary_model, trust_remote_code=True)
    tok2 = None
    if args.intersect_llama:
        print(f"Loading LLaMA tokenizer for intersection: {LLAMA_PATH}")
        tok2 = AutoTokenizer.from_pretrained(LLAMA_PATH, trust_remote_code=True)
    os.makedirs(args.output_dir, exist_ok=True)

    summary = {}
    for n in args.n:
        print(f"\n{'='*70}\nBuilding N={n} ...\n{'='*70}")
        samples = build_per_n(
            tok, n, args.samples, args.seed, args.neigh_min, args.neigh_cap, tok2=tok2
        )
        out_path = os.path.join(
            args.output_dir, f"kamel_{n}tok_mcf_{len(samples)}_seed{args.seed}{args.suffix}.json"
        )
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)
        print(f"[N={n}] wrote {len(samples)} samples → {out_path}")

        # quick stats
        rel_counts = defaultdict(int)
        neigh_lens = []
        for s in samples:
            rel_counts[s["requested_rewrite"]["relation_id"]] += 1
            neigh_lens.append(len(s["neighborhood_prompts"]))
        summary[n] = {
            "path": out_path,
            "n_samples": len(samples),
            "n_relations": len(rel_counts),
            "neigh_mean": sum(neigh_lens) / len(neigh_lens) if neigh_lens else 0,
            "neigh_min": min(neigh_lens) if neigh_lens else 0,
            "neigh_max": max(neigh_lens) if neigh_lens else 0,
        }

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for n, s in summary.items():
        print(f"N={n}: {s['n_samples']} samples, {s['n_relations']} relations, "
              f"neigh mean={s['neigh_mean']:.1f} [{s['neigh_min']}..{s['neigh_max']}]")
        print(f"     {s['path']}")


if __name__ == "__main__":
    main()
