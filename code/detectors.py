"""A shared single-document interface. Models and source dependencies stay outside the package."""

from __future__ import annotations
import math
import numpy as np
import torch


@torch.inference_mode()
def source_nts(logits, labels):
    """Original, unrevised NTS function on the same causal logits."""
    from TeSeN.detector import TeSeN

    det = TeSeN.__new__(TeSeN)
    mask = torch.ones((1, len(labels)), dtype=torch.float16, device=logits.device)
    return float(
        det.Temperature_Sensitivity_sample(
            logits.unsqueeze(0), labels.unsqueeze(0), mask, T1=0.7, T2=1.4
        )
    )


@torch.inference_mode()
def cpd_one(model, ids, logits, chunk=96, check=False):
    """CPD at k=1. The short distribution for x[t] uses only x[t-1].

    Deduplicate the one-token inputs within a text. Gather logits by position
    before evaluating the conditional mean and variance under the full distribution.
    """
    if ids.ndim != 1 or logits.ndim != 2 or len(logits) + 1 != len(ids) or len(ids) < 2:
        raise ValueError("bad alignment")
    short_ids, inverse = torch.unique(ids[:-1], sorted=True, return_inverse=True)
    lookup = model(input_ids=short_ids[:, None], use_cache=False).logits[:, -1, :]
    if lookup.shape[1] != logits.shape[1] or lookup.dtype != logits.dtype:
        raise ValueError("unaligned model outputs")
    acc = torch.zeros(2, dtype=torch.float64, device=ids.device)
    for i in range(0, len(inverse), chunk):
        sl = slice(i, i + chunk)
        full = logits[sl].float()
        short = lookup.index_select(0, inverse[sl]).float()
        d = full - short
        p = full.softmax(-1)
        d = d - (p * d).sum(-1, keepdim=True)
        rem = d.gather(1, ids[1:][sl, None])[:, 0]
        var = (p * d.square()).sum(-1)
        acc[0] += rem.double().sum()
        acc[1] += var.double().sum()
    v, var = acc.tolist()
    score = v / math.sqrt(max(var, 1.0e-8))
    if check:
        from CPD import context_scores

        ref = context_scores(model, ids, logits, 1, 1, 1024, False, True, {})["CPD_k1"]
        np.testing.assert_allclose(score, ref, atol=1.0e-5, rtol=1.0e-5)
    return score


def encode(tokenizer, text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("nonempty text required")
    enc = tokenizer(
        text,
        return_tensors="pt",
        return_token_type_ids=False,
        return_attention_mask=True,
        truncation=True,
        max_length=512,
    )
    ids = enc.input_ids
    if ids.ndim != 2 or ids.shape[0] != 1 or not (2 <= ids.size(-1) <= 512):
        raise ValueError("text must give 2 to 512 token IDs after truncation")
    if not enc.attention_mask.bool().all():
        raise ValueError("padding is unsupported")
    return ids[0]
