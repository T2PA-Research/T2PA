"""Extract per-prefix moments from a local Falcon checkpoint, with no remote inference.

Use a fresh directory per snapshot. Restart only with the same verified data,
code, tokenizer, weights and software versions. Existing blocks are checked
against the unaltered token sequence before use.
"""

from pathlib import Path
import sys, json, argparse
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from features import trace, COLS
from benchmark import SPLITS, rows
from detectors import encode, source_nts, cpd_one
from candidate_suite import controls
from thermal import profile
from assignment import from_logits, apply_matrix

EXTRA = ("E_all", "X_ar", "X_es", "X_fr", "X_zh")
ALL = (*SPLITS, *EXTRA, "panel")


def texts(nts, key, panel):
    if key != "panel":
        return [r["generation"] for r in rows(nts, key)]
    doc = json.loads((panel / "unlabeled_inputs.json").read_text())
    if len(doc) != 5399:
        raise ValueError("wrong panel size")
    return doc


@torch.inference_mode()
def single(model, seq, cpd=True, check=False):
    if (
        model.training
        or seq.ndim != 1
        or seq.dtype != torch.long
        or not 2 <= len(seq) <= 512
    ):
        raise ValueError(
            "causal forward expects 2 to 512 input IDs and evaluation mode"
        )
    ids = seq.to(model.get_input_embeddings().weight.device)
    x = ids[None, :]
    raw = model(input_ids=x, attention_mask=torch.ones_like(x)).logits[0]
    z = raw[:-1]
    y = ids[1:]
    if z.dtype != torch.bfloat16 or z.shape != (len(y), 65024):
        raise ValueError("wrong logit dtype or sequence alignment")
    val, axis = from_logits(z, y, controls=True)
    val["self_repeat"] = (
        raw.float().log_softmax(-1).gather(1, ids[:, None])[:, 0].double().mean().item()
    )
    mat = trace(
        z[None, :, :], y[None, :], torch.ones_like(y[None, :], dtype=torch.float16)
    )
    d = dict(zip(COLS, mat.T))
    if check:
        square = z.index_select(1, y).float() - z.amax(1).float()[:, None]
        alt, _ = apply_matrix(square.cpu().numpy(), y.cpu().numpy(), d, controls=True)
        for k, v in alt.items():
            np.testing.assert_allclose(v, val[k], atol=2e-10, rtol=1e-12)
    edge = np.array([0, len(y)])
    val.update({nm: q[0] for nm, q in controls(d, edge).items()})
    val["tdp"] = profile(d, edge)["score"][0]
    val["r0"] = source_nts(z, y)
    if cpd:
        val["cpd"] = cpd_one(model, ids, z)
    if not np.isfinite(list(val.values()) + list(axis.values())).all():
        raise ArithmeticError("nonfinite prediction")
    return val, axis


def blocks(model, tk, key, docs, out):
    path = out / key
    path.mkdir(parents=True, exist_ok=True)
    cpd = not key.startswith("X_")
    for i in range(0, len(docs), 48):
        j = min(len(docs), i + 48)
        seqs = [encode(tk, t) for t in docs[i:j]]
        ptr = np.r_[0, np.cumsum([len(x) for x in seqs])]
        ids = np.concatenate([x.numpy() for x in seqs])
        p = path / f"chunk-{i:05d}.npz"
        if not p.exists():
            pairs = [single(model, x, cpd, k == 0) for k, x in enumerate(seqs)]
            a, b = [pd.DataFrame(z) for z in zip(*pairs)]
            part = p.with_suffix(".partial")
            with part.open("wb") as f:
                np.savez(
                    f,
                    score=a.values,
                    keys=np.array(list(a)),
                    detail=b.values,
                    fields=np.array(list(b)),
                    ids=ids,
                    offset=ptr,
                )
            part.replace(p)
        with np.load(p, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ids"], ids)
            np.testing.assert_array_equal(z["offset"], ptr)
            a = pd.DataFrame(z["score"], columns=z["keys"].tolist())
            b = pd.DataFrame(z["detail"], columns=z["fields"].tolist())
            assert a.shape == (len(seqs), 39 + int(cpd)) and b.shape == (len(seqs), 10)
            assert a.columns.is_unique and b.columns.is_unique
            np.testing.assert_array_equal(np.diff(ptr) - 1, b.positions)
            yield a, b, ids, ptr
        print(key, i, j, flush=True)


def condense(stream, key, out, expected):
    vals = []
    summary = []
    encoded = []
    lengths = []
    for a, b, ids, ptr in stream:
        vals.append(a)
        summary.append(b)
        encoded.append(ids)
        lengths.extend(np.diff(ptr))
    table = pd.concat(vals, ignore_index=True)
    detail = pd.concat(summary, ignore_index=True)
    assert len(table) == len(detail) == expected
    assert np.isfinite(table.values).all() and np.isfinite(detail.values).all()
    np.testing.assert_array_equal(detail.positions, np.array(lengths) - 1)
    table.to_csv(out / (key + ".csv"), index=False)
    detail.to_csv(out / (key + "_axes.csv"), index=False)
    off = np.r_[0, np.cumsum(lengths)]
    np.savez(out / (key + "_tokens.npz"), ids=np.concatenate(encoded), offset=off)


def load(model):
    tk = AutoTokenizer.from_pretrained(
        model, local_files_only=True, trust_remote_code=False
    )
    m, info = AutoModelForCausalLM.from_pretrained(
        model,
        torch_dtype=torch.bfloat16,
        output_loading_info=True,
        local_files_only=True,
        trust_remote_code=True,
        use_safetensors=True,
    )
    if any(
        info.get(k)
        for k in ("mismatched_keys", "unexpected_keys", "missing_keys", "error_msgs")
    ):
        raise ValueError("checkpoint mismatch")
    if "transformers_modules." not in type(m).__module__:
        raise ValueError("use pinned Falcon implementation")
    return m.eval().requires_grad_(False).cuda(), tk


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("nts", "model", "panel", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--allow-verified-falcon-code", action="store_true", required=True)
    p.add_argument("--split", nargs="+", choices=ALL, default=ALL)
    p.add_argument("--cap-mib", type=int, default=14600)
    a = p.parse_args()
    if torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA device required")
    if not __debug__:
        raise RuntimeError("please run without -O")
    sys.path.append(str(a.nts.resolve()))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, total = torch.cuda.mem_get_info(0)
    if free / 2**20 < a.cap_mib + 600:
        raise RuntimeError("insufficient GPU headroom")
    torch.cuda.set_per_process_memory_fraction(a.cap_mib * 2**20 / total, 0)
    model, tk = load(a.model)
    a.output.mkdir(parents=True, exist_ok=True)
    for key in a.split:
        docs = texts(a.nts, key, a.panel)
        condense(blocks(model, tk, key, docs, a.output), key, a.output, len(docs))
        if key == "panel":
            with (
                np.load(a.panel / "unlabeled_inputs.npz") as source,
                np.load(a.output / "panel_tokens.npz") as generated,
            ):
                for k in ("ids", "offset"):
                    np.testing.assert_array_equal(source[k], generated[k])


if __name__ == "__main__":
    main()
