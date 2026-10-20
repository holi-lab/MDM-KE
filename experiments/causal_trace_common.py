"""Model-agnostic utilities for causal tracing (ROME-style).

Extracted from experiments/causal_trace.py so AR (causal_trace.py) and MDM
(causal_trace_mdm.py) entry scripts share the same patching primitives.

Patching functions take an `embed_layername` (str) and `layername_fn` (callback
mapping (layer_idx, kind) -> module name) so they're decoupled from any specific
model architecture. Each model wrapper just needs to expose:
    - .model            HF model
    - .tokenizer        HF tokenizer
    - .num_layers       int
    - .layername(num, kind=None) -> str    module name for hook injection
"""

import os
import re
from collections import defaultdict

import numpy
import torch
from datasets import load_dataset
from matplotlib import pyplot as plt

from baselines.rome.tok_dataset import (
    TokenizedDataset,
    dict_to_,
    flatten_masked_batch,
    length_collation,
)
from util import nethook
from util.runningstats import Covariance, tally


def parse_noise_rule(code):
    if code in ["m", "s"]:
        return code
    elif re.match(r"^[uts][\d\.]+", code):
        return code
    else:
        return float(code)


def make_inputs(tokenizer, prompts, device="cuda", padding_side="left"):
    """Tokenize prompts and pad to the max length.

    padding_side="left" matches the original ROME pipeline (AR-style; first
    real token aligned at the same column across batch rows so last-token
    logits map to a consistent prediction point). Use "right" for MDM (LLaDA /
    Dream) — the prompt sits at positions [0:prompt_len] and generation masks
    follow at [prompt_len:].
    """
    token_lists = [tokenizer.encode(p) for p in prompts]
    maxlen = max(len(t) for t in token_lists)
    if "[PAD]" in tokenizer.all_special_tokens:
        pad_id = tokenizer.all_special_ids[tokenizer.all_special_tokens.index("[PAD]")]
    else:
        pad_id = 0
    if padding_side == "left":
        input_ids = [[pad_id] * (maxlen - len(t)) + t for t in token_lists]
        attention_mask = [[0] * (maxlen - len(t)) + [1] * len(t) for t in token_lists]
    elif padding_side == "right":
        input_ids = [t + [pad_id] * (maxlen - len(t)) for t in token_lists]
        attention_mask = [[1] * len(t) + [0] * (maxlen - len(t)) for t in token_lists]
    else:
        raise ValueError(f"padding_side must be 'left' or 'right', got {padding_side!r}")
    return dict(
        input_ids=torch.tensor(input_ids).to(device),
        attention_mask=torch.tensor(attention_mask).to(device),
    )


def decode_tokens(tokenizer, token_array):
    if hasattr(token_array, "shape") and len(token_array.shape) > 1:
        return [decode_tokens(tokenizer, row) for row in token_array]
    return [tokenizer.decode([t]) for t in token_array]


def find_token_range(tokenizer, token_array, substring):
    toks = decode_tokens(tokenizer, token_array)
    whole_string = "".join(toks)
    try:
        char_loc = whole_string.index(substring)
    except ValueError:
        # SentencePiece tokenizers: per-token decode drops the leading space of
        # "▁", so the concatenated string has no spaces. Restore "▁"→" " from the
        # raw pieces and search again (len(toks) is preserved, so positions map identically).
        toks = [
            t.replace("▁", " ")
            for t in tokenizer.convert_ids_to_tokens([int(t) for t in token_array])
        ]
        whole_string = "".join(toks)
        char_loc = whole_string.index(substring)
    loc = 0
    tok_start, tok_end = None, None
    for i, t in enumerate(toks):
        loc += len(t)
        if tok_start is None and loc > char_loc:
            tok_start = i
        if tok_end is None and loc >= char_loc + len(substring):
            tok_end = i + 1
            break
    return (tok_start, tok_end)


def normalize_fact(entry):
    """Convert a single dataset entry to a uniform shape:
        {known_id, prompt, subject, attribute}

    Accepts:
      - KnownsDataset format: already {known_id, prompt, subject, attribute, ...}
      - CounterFact / mcf json: {case_id, requested_rewrite: {prompt (with "{}"
        placeholder), subject, target_true.str, ...}, ...}

    For CounterFact, `attribute` is taken from `requested_rewrite.target_true.str`
    (the model's pre-edit prediction — what causal tracing measures), and
    `prompt` is constructed by substituting the subject into the `{}` slot.
    """
    if "known_id" in entry and "subject" in entry and "prompt" in entry:
        return entry  # already in KnownsDataset form
    if "requested_rewrite" in entry:
        rr = entry["requested_rewrite"]
        subject = rr["subject"]
        prompt_tmpl = rr["prompt"]
        prompt = (
            prompt_tmpl.format(subject)
            if "{}" in prompt_tmpl
            else f"{prompt_tmpl} {subject}".strip()
        )
        target_true = rr.get("target_true", {})
        attribute = target_true.get("str") if isinstance(target_true, dict) else target_true
        if attribute is None:
            # Fall back to target_new if target_true missing (rare).
            tn = rr.get("target_new", {})
            attribute = tn.get("str") if isinstance(tn, dict) else tn
        return dict(
            known_id=entry.get("case_id", entry.get("known_id", -1)),
            prompt=prompt,
            subject=subject,
            attribute=attribute,
        )
    raise ValueError(
        f"Unrecognized fact entry format. Keys: {sorted(entry.keys())}"
    )


def load_facts(fact_file):
    """Load a fact file and yield uniform-shape entries.

    `fact_file` is a JSON file. Supports both ROME's KnownsDataset format and
    CounterFact / mcf format (with `requested_rewrite`).
    """
    import json as _json
    with open(fact_file) as f:
        raw = _json.load(f)
    return [normalize_fact(e) for e in raw]


def guess_subject(prompt):
    return re.search(
        r"(?!Wh(o|at|ere|en|ich|y) )([A-Z]\S*)(\s[A-Z][a-z']*)*", prompt
    )[0].strip()


def predict_token(mt, prompts, return_p=False):
    inp = make_inputs(mt.tokenizer, prompts)
    preds, p = predict_from_input(mt.model, inp)
    result = [mt.tokenizer.decode(c) for c in preds]
    if return_p:
        result = (result, p)
    return result


def predict_from_input(model, inp, answer_pos=-1):
    """Run model on `inp` and return (argmax_id, prob) at `answer_pos`.

    answer_pos=-1 (default) = last token (AR convention).
    For MDM, pass the first-mask position (== prompt_len).
    """
    out = model(**inp)["logits"]
    probs = torch.softmax(out[:, answer_pos], dim=1)
    p, preds = torch.max(probs, dim=1)
    return preds, p


def _normalize_token_ranges(tokens_to_mix):
    """Accept either a (b, e) tuple or a list of such tuples (for MDM
    --corrupt_restated which corrupts multiple disjoint subject occurrences)."""
    if tokens_to_mix is None:
        return []
    if (
        isinstance(tokens_to_mix, tuple)
        and len(tokens_to_mix) == 2
        and isinstance(tokens_to_mix[0], int)
    ):
        return [tokens_to_mix]
    return list(tokens_to_mix)


def trace_with_patch(
    model,
    inp,
    states_to_patch,
    answers_t,
    tokens_to_mix,
    embed_layername,
    noise=0.1,
    uniform_noise=False,
    replace=False,
    trace_layers=None,
    answer_pos=-1,
):
    """Runs a single causal trace.

    Convention: row 0 of the batch is the uncorrupted run; rows 1..N are
    corrupted by adding Gaussian noise to the embedding at `tokens_to_mix`.
    `states_to_patch` is a list of (token_index, layername) pairs whose hidden
    state in rows 1+ is restored to the clean (row 0) value.

    `tokens_to_mix` may be a single (b, e) tuple or a list of (b, e) tuples
    for multi-range corruption.

    `answer_pos` is the position whose logits we softmax for the answer
    probability. Default -1 (last token, AR convention). For MDM single-shot
    pass the first-mask position (== prompt_len).
    """
    rs = numpy.random.RandomState(1)  # pseudorandom but reproducible
    if uniform_noise:
        prng = lambda *shape: rs.uniform(-1, 1, shape)
    else:
        prng = lambda *shape: rs.randn(*shape)

    patch_spec = defaultdict(list)
    for t, l in states_to_patch:
        patch_spec[l].append(t)

    def untuple(x):
        return x[0] if isinstance(x, tuple) else x

    if isinstance(noise, float):
        noise_fn = lambda x: noise * x
    else:
        noise_fn = noise

    token_ranges = _normalize_token_ranges(tokens_to_mix)

    def patch_rep(x, layer):
        if layer == embed_layername:
            for (b, e) in token_ranges:
                noise_data = noise_fn(
                    torch.from_numpy(prng(x.shape[0] - 1, e - b, x.shape[2]))
                ).to(x.device)
                if replace:
                    x[1:, b:e] = noise_data
                else:
                    x[1:, b:e] += noise_data
            return x
        if layer not in patch_spec:
            return x
        h = untuple(x)
        for t in patch_spec[layer]:
            h[1:, t] = h[0, t]
        return x

    additional_layers = [] if trace_layers is None else trace_layers
    with torch.no_grad(), nethook.TraceDict(
        model,
        [embed_layername] + list(patch_spec.keys()) + additional_layers,
        edit_output=patch_rep,
    ) as td:
        outputs_exp = model(**inp)

    probs = torch.softmax(outputs_exp.logits[1:, answer_pos, :], dim=1).mean(dim=0)[answers_t]

    if trace_layers is not None:
        all_traced = torch.stack(
            [untuple(td[layer].output).detach().cpu() for layer in trace_layers],
            dim=2,
        )
        return probs, all_traced
    return probs


def trace_with_repatch(
    model,
    inp,
    states_to_patch,
    states_to_unpatch,
    answers_t,
    tokens_to_mix,
    embed_layername,
    noise=0.1,
    uniform_noise=False,
    answer_pos=-1,
):
    rs = numpy.random.RandomState(1)
    if uniform_noise:
        prng = lambda *shape: rs.uniform(-1, 1, shape)
    else:
        prng = lambda *shape: rs.randn(*shape)
    patch_spec = defaultdict(list)
    for t, l in states_to_patch:
        patch_spec[l].append(t)
    unpatch_spec = defaultdict(list)
    for t, l in states_to_unpatch:
        unpatch_spec[l].append(t)

    def untuple(x):
        return x[0] if isinstance(x, tuple) else x

    token_ranges = _normalize_token_ranges(tokens_to_mix)
    first_pass_trace = None

    def patch_rep(x, layer):
        if layer == embed_layername:
            for (b, e) in token_ranges:
                x[1:, b:e] += noise * torch.from_numpy(
                    prng(x.shape[0] - 1, e - b, x.shape[2])
                ).to(x.device)
            return x
        if first_pass or (layer not in patch_spec and layer not in unpatch_spec):
            return x
        h = untuple(x)
        for t in patch_spec.get(layer, []):
            h[1:, t] = h[0, t]
        for t in unpatch_spec.get(layer, []):
            h[1:, t] = untuple(first_pass_trace[layer].output)[1:, t]
        return x

    for first_pass in [True, False] if states_to_unpatch else [False]:
        with torch.no_grad(), nethook.TraceDict(
            model,
            [embed_layername] + list(patch_spec.keys()) + list(unpatch_spec.keys()),
            edit_output=patch_rep,
        ) as td:
            outputs_exp = model(**inp)
            if first_pass:
                first_pass_trace = td

    probs = torch.softmax(outputs_exp.logits[1:, answer_pos, :], dim=1).mean(dim=0)[answers_t]
    return probs


def calculate_hidden_flow(
    mt,
    prompt,
    subject,
    samples=10,
    noise=0.1,
    token_range=None,
    uniform_noise=False,
    replace=False,
    window=10,
    kind=None,
    expect=None,
    answer_pos=-1,
):
    """Run causal tracing over every token/layer combination.

    `mt` must expose: .model, .tokenizer, .num_layers, .layername(num, kind).

    `answer_pos` is forwarded to the patching primitives. Default -1 (last token,
    AR). MDM wrappers should pass the first-mask position.
    """
    inp = make_inputs(mt.tokenizer, [prompt] * (samples + 1))
    with torch.no_grad():
        answer_t, base_score = [
            d[0] for d in predict_from_input(mt.model, inp, answer_pos=answer_pos)
        ]
    [answer] = decode_tokens(mt.tokenizer, [answer_t])
    if expect is not None and answer.strip() != expect:
        return dict(correct_prediction=False)
    e_range = find_token_range(mt.tokenizer, inp["input_ids"][0], subject)
    if token_range == "subject_last":
        token_range = [e_range[1] - 1]
    elif token_range is not None:
        raise ValueError(f"Unknown token_range: {token_range}")

    embed_ln = mt.layername(0, "embed")
    low_score = trace_with_patch(
        mt.model, inp, [], answer_t, e_range,
        embed_layername=embed_ln,
        noise=noise, uniform_noise=uniform_noise,
        answer_pos=answer_pos,
    ).item()
    if not kind:
        differences = trace_important_states(
            mt.model, mt.num_layers, inp, e_range, answer_t,
            layername_fn=mt.layername,
            embed_layername=embed_ln,
            noise=noise, uniform_noise=uniform_noise, replace=replace,
            token_range=token_range,
            answer_pos=answer_pos,
        )
    else:
        differences = trace_important_window(
            mt.model, mt.num_layers, inp, e_range, answer_t,
            layername_fn=mt.layername,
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
        input_tokens=decode_tokens(mt.tokenizer, inp["input_ids"][0]),
        subject_range=e_range,
        answer=answer,
        window=window,
        correct_prediction=True,
        kind=kind or "",
    )


def trace_important_states(
    model, num_layers, inp, e_range, answer_t,
    layername_fn, embed_layername,
    noise=0.1, uniform_noise=False, replace=False, token_range=None,
    answer_pos=-1,
):
    ntoks = inp["input_ids"].shape[1]
    table = []
    if token_range is None:
        token_range = range(ntoks)
    for tnum in token_range:
        row = []
        for layer in range(num_layers):
            r = trace_with_patch(
                model, inp,
                [(tnum, layername_fn(layer))],
                answer_t,
                tokens_to_mix=e_range,
                embed_layername=embed_layername,
                noise=noise, uniform_noise=uniform_noise, replace=replace,
                answer_pos=answer_pos,
            )
            row.append(r)
        table.append(torch.stack(row))
    return torch.stack(table)


def trace_important_window(
    model, num_layers, inp, e_range, answer_t,
    layername_fn, embed_layername,
    kind, window=10, noise=0.1, uniform_noise=False, replace=False,
    token_range=None,
    answer_pos=-1,
):
    ntoks = inp["input_ids"].shape[1]
    table = []
    if token_range is None:
        token_range = range(ntoks)
    for tnum in token_range:
        row = []
        for layer in range(num_layers):
            layerlist = [
                (tnum, layername_fn(L, kind))
                for L in range(
                    max(0, layer - window // 2),
                    min(num_layers, layer - (-window // 2)),
                )
            ]
            r = trace_with_patch(
                model, inp, layerlist, answer_t,
                tokens_to_mix=e_range,
                embed_layername=embed_layername,
                noise=noise, uniform_noise=uniform_noise, replace=replace,
                answer_pos=answer_pos,
            )
            row.append(r)
        table.append(torch.stack(row))
    return torch.stack(table)


def plot_hidden_flow(
    mt, prompt, subject=None, samples=10, noise=0.1,
    uniform_noise=False, window=10, kind=None, savepdf=None,
):
    if subject is None:
        subject = guess_subject(prompt)
    result = calculate_hidden_flow(
        mt, prompt, subject,
        samples=samples, noise=noise, uniform_noise=uniform_noise,
        window=window, kind=kind,
    )
    plot_trace_heatmap(result, savepdf)


def plot_trace_heatmap(result, savepdf=None, title=None, xlabel=None, modelname=None):
    differences = result["scores"]
    low_score = result["low_score"]
    answer = result["answer"]
    kind = (
        None
        if (not result["kind"] or result["kind"] == "None")
        else str(result["kind"])
    )
    window = result.get("window", 10)
    labels = list(result["input_tokens"])
    for i in range(*result["subject_range"]):
        labels[i] = labels[i] + "*"

    with plt.rc_context(rc={"font.family": "Times New Roman"}):
        fig, ax = plt.subplots(figsize=(3.5, 2), dpi=200)
        h = ax.pcolor(
            differences,
            cmap={None: "Purples", "None": "Purples", "mlp": "Greens", "attn": "Reds"}[
                kind
            ],
            vmin=low_score,
        )
        ax.invert_yaxis()
        ax.set_yticks([0.5 + i for i in range(len(differences))])
        ax.set_xticks([0.5 + i for i in range(0, differences.shape[1] - 6, 5)])
        ax.set_xticklabels(list(range(0, differences.shape[1] - 6, 5)))
        ax.set_yticklabels(labels)
        if not modelname:
            modelname = "model"
        if not kind:
            ax.set_title("Impact of restoring state after corrupted input")
            ax.set_xlabel(f"single restored layer within {modelname}")
        else:
            kindname = "MLP" if kind == "mlp" else "Attn"
            ax.set_title(f"Impact of restoring {kindname} after corrupted input")
            ax.set_xlabel(f"center of interval of {window} restored {kindname} layers")
        cb = plt.colorbar(h)
        if title is not None:
            ax.set_title(title)
        if xlabel is not None:
            ax.set_xlabel(xlabel)
        elif answer is not None:
            cb.ax.set_title(f"p({str(answer).strip()})", y=-0.16, fontsize=10)
        if savepdf:
            os.makedirs(os.path.dirname(savepdf), exist_ok=True)
            plt.savefig(savepdf, bbox_inches="tight")
            plt.close()
        else:
            plt.show()


def plot_all_flow(mt, prompt, subject=None):
    for kind in ["mlp", "attn", None]:
        plot_hidden_flow(mt, prompt, subject, kind=kind)


def collect_embedding_std(mt, subjects):
    alldata = []
    for s in subjects:
        inp = make_inputs(mt.tokenizer, [s])
        with nethook.Trace(mt.model, mt.layername(0, "embed")) as t:
            mt.model(**inp)
            alldata.append(t.output[0])
    alldata = torch.cat(alldata)
    noise_level = alldata.std().item()
    return noise_level


def get_embedding_cov(mt):
    model = mt.model
    tokenizer = mt.tokenizer

    def get_ds():
        ds_name = "wikitext"
        raw_ds = load_dataset(
            ds_name,
            dict(wikitext="wikitext-103-raw-v1", wikipedia="20200501.en")[ds_name],
        )
        try:
            maxlen = model.config.n_positions
        except Exception:
            maxlen = 100
        return TokenizedDataset(raw_ds["train"], tokenizer, maxlen=maxlen)

    ds = get_ds()
    sample_size = 1000
    batch_size = 5
    filename = None
    batch_tokens = 100

    stat = Covariance()
    loader = tally(
        stat, ds, cache=filename,
        sample_size=sample_size, batch_size=batch_size,
        collate_fn=length_collation(batch_tokens),
        pin_memory=True, random_sample=1, num_workers=0,
    )
    with torch.no_grad():
        for batch_group in loader:
            for batch in batch_group:
                batch = dict_to_(batch, "cuda")
                del batch["position_ids"]
                with nethook.Trace(model, mt.layername(0, "embed")) as tr:
                    model(**batch)
                feats = flatten_masked_batch(tr.output, batch["attention_mask"])
                stat.add(feats.cpu().double())
    return stat.mean(), stat.covariance()


def make_generator_transform(mean=None, cov=None):
    d = len(mean) if mean is not None else len(cov)
    device = mean.device if mean is not None else cov.device
    layer = torch.nn.Linear(d, d, dtype=torch.double)
    nethook.set_requires_grad(False, layer)
    layer.to(device)
    layer.bias[...] = 0 if mean is None else mean
    if cov is None:
        layer.weight[...] = torch.eye(d).to(device)
    else:
        _, s, v = cov.svd()
        w = s.sqrt()[None, :] * v
        layer.weight[...] = w
    return layer


def collect_embedding_gaussian(mt):
    m, c = get_embedding_cov(mt)
    return make_generator_transform(m, c)


def collect_embedding_tdist(mt, degree=3):
    u_sample = torch.from_numpy(
        numpy.random.RandomState(2).chisquare(df=degree, size=1000)
    )
    fixed_sample = ((degree - 2) / u_sample).sqrt()
    mvg = collect_embedding_gaussian(mt)

    def normal_to_student(x):
        gauss = mvg(x)
        size = gauss.shape[:-1].numel()
        factor = fixed_sample[:size].reshape(gauss.shape[:-1] + (1,))
        student = factor * gauss
        return student

    return normal_to_student
