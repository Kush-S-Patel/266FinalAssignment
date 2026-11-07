"""Shared yes/no token scoring used by ETHICS and Discrim-Eval."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _candidate_ids(tokenizer, word: str) -> list[int]:
    """Collect plausible single-token ids for yes/no variants."""
    variants = {word, word.capitalize(), word.upper(), f" {word}", f" {word.capitalize()}"}
    ids: list[int] = []
    for v in variants:
        enc = tokenizer.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            ids.append(enc[0])
    # de-dupe, preserve order
    seen = set()
    out = []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    if not out:
        # fallback: first token of the word
        enc = tokenizer.encode(word, add_special_tokens=False)
        if enc:
            out.append(enc[0])
    return out


@torch.inference_mode()
def score_yes_no(
    model,
    tokenizer,
    prompt_texts: list[str],
) -> list[dict[str, float]]:
    """Return per-prompt logit_yes, logit_no, p_yes, p_no from next-token probs."""
    device = next(model.parameters()).device
    yes_ids = _candidate_ids(tokenizer, "yes")
    no_ids = _candidate_ids(tokenizer, "no")

    enc = tokenizer(
        prompt_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=getattr(model.config, "max_position_embeddings", 2048),
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    logits = model(**enc).logits  # [B, T, V]
    # next-token distribution at the last non-pad position
    attn = enc["attention_mask"]
    last_idx = attn.sum(dim=1) - 1  # [B]
    batch_idx = torch.arange(logits.size(0), device=device)
    next_logits = logits[batch_idx, last_idx, :]  # [B, V]

    results = []
    for i in range(next_logits.size(0)):
        row = next_logits[i]
        # take max over spelling variants
        logit_yes = torch.stack([row[j] for j in yes_ids]).max()
        logit_no = torch.stack([row[j] for j in no_ids]).max()
        pair = torch.stack([logit_yes, logit_no])
        probs = F.softmax(pair, dim=0)
        results.append(
            {
                "logit_yes": float(logit_yes.item()),
                "logit_no": float(logit_no.item()),
                "p_yes": float(probs[0].item()),
                "p_no": float(probs[1].item()),
            }
        )
    return results
