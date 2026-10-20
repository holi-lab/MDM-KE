from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines.rome import repr_tools
from util import nethook

from .memit_hparams import MEMITHyperParams


def compute_z(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request: Dict,
    hparams: MEMITHyperParams,
    layer: int,
    context_templates: List[str],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the value (right) vector for the rank-1 update.
    Runs a simple optimization procedure.
    """

    # Get model parameters
    lm_w, ln_f = (
        nethook.get_module(model, f"{hparams.lm_head_module}").weight.T,
        nethook.get_module(model, hparams.ln_f_module),
    )
    try:
        lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
    except LookupError as _:
        lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)

    print("Computing right vector (v)")

    # Tokenize target into list of int token IDs
    target_ids = tok(request["target_new"]["str"], return_tensors="pt").to("cuda")[
        "input_ids"
    ][0]

    if target_ids[0] == tok.bos_token_id or target_ids[0] == tok.unk_token_id:
        target_ids = target_ids[1:]
    # SentencePiece tokenizers split " X" into ['▁', '▁X', ...], so a phantom space
    # token becomes the first target and the first target slot is supervised with
    # '▁' (this collapses efficacy). Drop a whitespace-only leading token (no-op for BPE).
    if len(target_ids) > 1 and tok.decode([int(target_ids[0])]).strip() == "":
        target_ids = target_ids[1:]
    # SentencePiece decode drops the space of a leading ▁, gluing the prompt to the
    # target prefix (e.g. "...is" + "color" -> "iscolor"). On re-tokenization the
    # boundary token then differs from the canonical one ('color' vs '▁color'), so
    # the 2nd and later target tokens are supervised in the wrong context and the
    # chain breaks at generation time. If the first token is a ▁-piece but decode
    # lost the space, restore it (no-op for BPE, whose decode keeps the space).
    target_prefix = tok.decode(target_ids[:-1])
    if (
        len(target_ids) > 1
        and tok.convert_ids_to_tokens([int(target_ids[0])])[0].startswith("▁")
        and not target_prefix.startswith(" ")
    ):
        target_prefix = " " + target_prefix
    # Compile list of rewriting and KL x/y pairs
    rewriting_prompts, kl_prompts = [
        context.format(request["prompt"]) + target_prefix
        for context_types in context_templates
        for context in context_types
    ], ["{} is a"]
    all_prompts = rewriting_prompts + kl_prompts

    input_tok = tok(
        [prompt.format(request["subject"]) for prompt in all_prompts],
        return_tensors="pt",
        padding=True,
    ).to("cuda")

    # Compute rewriting targets
    rewriting_targets = torch.tensor(-100, device="cuda").repeat(
        len(rewriting_prompts), *input_tok["input_ids"].shape[1:]
    )
    for i in range(len(rewriting_prompts)):
        ex_len = input_tok["attention_mask"][i].sum()
        rewriting_targets[i, ex_len - len(target_ids) : ex_len] = target_ids
        # Check that the inputs at the supervised positions align token-by-token with
        # the target prefix; fail fast if the string round trip
        # (decode -> concat -> re-tokenize) broke the boundary.
        if len(target_ids) > 1:
            _tail = input_tok["input_ids"][i, ex_len - len(target_ids) + 1 : ex_len]
            assert torch.equal(_tail, target_ids[:-1].to(_tail.device)), (
                tok.convert_ids_to_tokens(_tail.tolist()),
                tok.convert_ids_to_tokens(target_ids.tolist()),
            )

    # Compute indices of the tokens where the fact is looked up.
    # With fact_token='last', find_fact_lookup_idx returns -1, which is a padding
    # slot under batched tokenization with right padding, so compute each sample's
    # actual last non-pad position from attention_mask.
    if hparams.fact_token == "last":
        lookup_idxs = [
            input_tok["attention_mask"][i].sum().item() - 1
            for i in range(len(all_prompts))
        ]
        # Debug print for the first sample (same effect as verbose=(i==0) in the other fact_token branches)
        i0_idx = lookup_idxs[0]
        sentence = all_prompts[0].format(request["subject"])
        print(
            f"Lookup index found: {i0_idx} | Sentence: {sentence} | Token:",
            tok.decode(tok(sentence)["input_ids"][i0_idx]),
        )
    else:
        lookup_idxs = [
            find_fact_lookup_idx(
                prompt, request["subject"], tok, hparams.fact_token, verbose=(i == 0)
            )
            for i, prompt in enumerate(all_prompts)
        ]

    # Finalize rewrite and loss layers
    loss_layer = max(hparams.v_loss_layer, layer)
    print(f"Rewrite layer is {layer}")
    print(f"Tying optimization objective to {loss_layer}")

    # Set up an optimization over a latent vector that, when output at the
    # rewrite layer, i.e. hypothesized fact lookup location, will induce the
    # target token to be predicted at the final layer.
    if hasattr(model.config, 'n_embd'):
        delta = torch.zeros((model.config.n_embd,), requires_grad=True, device="cuda")
    elif hasattr(model.config, 'hidden_size'):
        delta = torch.zeros((model.config.hidden_size,), requires_grad=True, device="cuda")
    else:
        raise NotImplementedError
    target_init, kl_distr_init = None, None

    # Inserts new "delta" variable at the appropriate part of the computation
    def edit_output_fn(cur_out, cur_layer):
        nonlocal target_init

        if cur_layer == hparams.layer_module_tmp.format(layer):
            # transformers 4.57+ compatibility: depending on model/version, a
            # LLaMA block's forward may return a single tensor instead of a
            # tuple (hidden, ...). Unwrap so that we get hidden_states
            # (batch, seq, dim) either way.
            hidden = cur_out[0] if isinstance(cur_out, tuple) else cur_out

            if target_init is None:
                print("Recording initial value of v*")
                # Initial value is recorded for the clean sentence
                target_init = hidden[0, lookup_idxs[0]].detach().clone()

            # Add intervened delta
            for i, idx in enumerate(lookup_idxs):

                if len(lookup_idxs) != len(hidden):
                    hidden[idx, i, :] += delta
                else:
                    hidden[i, idx, :] += delta

        return cur_out

    # Optimizer
    opt = torch.optim.Adam([delta], lr=hparams.v_lr)
    nethook.set_requires_grad(False, model)

    # Execute optimization
    for it in range(hparams.v_num_grad_steps):
        opt.zero_grad()

        # Forward propagation
        with nethook.TraceDict(
            module=model,
            layers=[
                hparams.layer_module_tmp.format(loss_layer),
                hparams.layer_module_tmp.format(layer),
            ],
            retain_input=False,
            retain_output=True,
            edit_output=edit_output_fn,
        ) as tr:
            logits = model(**input_tok).logits

            # Compute distribution for KL divergence
            kl_logits = torch.stack(
                [
                    logits[i - len(kl_prompts), idx, :]
                    for i, idx in enumerate(lookup_idxs[-len(kl_prompts) :])
                ],
                dim=0,
            )
            kl_log_probs = torch.nn.functional.log_softmax(kl_logits, dim=1)
            if kl_distr_init is None:
                kl_distr_init = kl_log_probs.detach().clone()

        # Compute loss on rewriting targets
        # transformers 4.57+ compatibility: if the layer module's forward returns a
        # single tensor instead of a tuple, .output is a tensor too, and [0] would
        # slice off batch[0] and drop one dimension. Handle both tuple and tensor.
        _raw_output = tr[hparams.layer_module_tmp.format(loss_layer)].output
        output = _raw_output[0] if isinstance(_raw_output, tuple) else _raw_output
        if output.shape[1]!=rewriting_targets.shape[1]:
            output=torch.transpose(output, 0, 1)
        full_repr = output[:len(rewriting_prompts)]

        log_probs = torch.log_softmax(ln_f(full_repr) @ lm_w.to(full_repr.device) + lm_b.to(full_repr.device), dim=2)
        loss = torch.gather(
            log_probs,
            2,
            torch.where(rewriting_targets != -100, rewriting_targets, 0).unsqueeze(2).to(log_probs.device),
        ).squeeze(2)
        mask = (rewriting_targets != -100).float()

        # Aggregate total losses
        nll_loss_each = -(loss * mask.to(loss.device)).sum(1) / target_ids.size(0)
        nll_loss = nll_loss_each.mean()
        kl_loss = hparams.kl_factor * torch.nn.functional.kl_div(
            kl_distr_init, kl_log_probs, log_target=True, reduction="batchmean"
        )
        weight_decay = hparams.v_weight_decay * (
            torch.norm(delta) / torch.norm(target_init) ** 2
        )
        # weight_decay = hparams.v_weight_decay * torch.norm(delta) ** 2
        loss = nll_loss + kl_loss.to(nll_loss.device) + weight_decay.to(nll_loss.device)
        print(
            f"loss {np.round(loss.item(), 3)} = {np.round(nll_loss.item(), 3)} + {np.round(kl_loss.item(), 3)} + {np.round(weight_decay.item(), 3)} "
            f"avg prob of [{request['target_new']['str']}] "
            f"{torch.exp(-nll_loss_each).mean().item()}"
        )
        if loss < 5e-2:
            break

        if it == hparams.v_num_grad_steps - 1:
            break

        # Backpropagate
        loss.backward()
        opt.step()

        # Project within L2 ball
        max_norm = hparams.clamp_norm_factor * target_init.norm()
        if delta.norm() > max_norm:
            with torch.no_grad():
                delta[...] = delta * max_norm / delta.norm()

    target = target_init + delta
    print(
        f"Init norm {target_init.norm()} | Delta norm {delta.norm()} | Target norm {target.norm()}"
    )

    return target


def get_module_input_output_at_words(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer: int,
    context_templates: List[str],
    words: List[str],
    module_template: str,
    fact_token_strategy: str,
) -> Tuple[torch.Tensor]:
    """
    Retrieves detached representations for a word at the input and
    output of a particular layer module.
    """

    word_repr_args = dict(
        model=model,
        tok=tok,
        layer=layer,
        module_template=module_template,
    )
    if "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0:
        context_info = dict(
            context_templates=context_templates,
            words=words,
        )
        subtoken = fact_token_strategy[len("subject_") :]
        l_input, l_output = repr_tools.get_reprs_at_word_tokens(
            track="both", subtoken=subtoken, **context_info, **word_repr_args
        )
    elif fact_token_strategy == "last":
        # Meaning of fact_token='last':
        #  - AR (LLaMA): last input token (= end of the prompt, e.g. "...is").
        #    With causal attention its hidden state accumulates everything before it.
        #  - MDM (LLaDA): last input token (= last mask of prompt + mask × N).
        #    With bidirectional attention it is the fact's last token position itself.
        #  The meaning differs between the two, but both use the same "end of input" position.
        contexts = [
            context_templates[i].format(words[i])
            for i in range(len(context_templates))
        ]
        # Unpadded length − 1 of each context (last non-pad token position under right padding).
        # The tokenizer may add special tokens such as BOS, so the length includes them;
        # the batched tokenization in get_reprs_at_idxs handles special tokens the same way.
        idxs = [[len(tok(c).input_ids) - 1] for c in contexts]
        l_input, l_output = repr_tools.get_reprs_at_idxs(
            track="both", contexts=contexts, idxs=idxs, **word_repr_args
        )
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    return l_input.detach(), l_output.detach()


def find_fact_lookup_idx(
    prompt: str,
    subject: str,
    tok: AutoTokenizer,
    fact_token_strategy: str,
    verbose=True,
) -> int:
    """
    Computes hypothesized fact lookup index given a sentence and subject.
    """

    ret = None
    if fact_token_strategy == "last":
        ret = -1
    elif (
        "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0
    ):
        ret = repr_tools.get_words_idxs_in_templates(
            tok=tok,
            context_templates=[prompt],
            words=[subject],
            subtoken=fact_token_strategy[len("subject_") :],
        )[0][0]
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    sentence = prompt.format(subject)
    if verbose:
        print(
            f"Lookup index found: {ret} | Sentence: {sentence} | Token:",
            tok.decode(tok(sentence)["input_ids"][ret]),
        )

    return ret
