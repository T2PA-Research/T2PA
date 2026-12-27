"""Probe off-target token identity while preserving each observed log probability.

The intervention operates on the score matrix, not on tokens or labels.
It changes neither the original causal contexts nor the fitted decision rule.
"""

from pathlib import Path
import argparse
import fcntl
import json
import time
import numpy as np
import torch
from assignment import gather_evidence, posterior, score
from benchmark import rows
from detectors import encode

SEEDS = (718061, 886307, 478741)
COHORTS = ("panel", "R_test", "H_test")
CASES = ("free", "frequency")


def intervene(x, words, prev, seed, mode, check=False):
    if mode not in CASES:
        raise ValueError(mode)
    n, u = x.shape
    types, counts = np.unique(words, return_counts=True)
    assert prev.shape == words.shape == (n,) and len(types) == u
    freeze = (types[None, :] == words[:, None]) | (types[None, :] == prev[:, None])
    group = np.where(freeze, n + 1 + np.arange(u), counts if mode == "frequency" else 0)
    # A separate continuous random key shuffles each class independently.
    # Protected columns have unique class labels above n.
    rng = np.random.default_rng(seed)
    first = np.argsort(group, axis=1, kind="stable")
    second = np.argsort(group + rng.random(group.shape), axis=1, kind="stable")
    rid = np.arange(n)[:, None]
    result = np.empty_like(x)
    result[rid, first] = x[rid, second]
    if check:
        np.testing.assert_array_equal(result[freeze], x[freeze])
        np.testing.assert_array_equal(np.sort(result, axis=1), np.sort(x, axis=1))
        np.testing.assert_array_equal(group[rid, first], group[rid, second])
    return result


def outcome(x, t, d, prev, check=False):
    def value(a):
        return score(posterior(a, t, d["logz"], d["entropy"]), d)[0]["rpa"]

    out = [value(x)]
    for mode in CASES:
        out.extend(value(intervene(x, t, prev, s, mode, check)) for s in SEEDS)
    return np.asarray(out, dtype=np.float64)


@torch.inference_mode()
def candidate(model, ids, check):
    z = ids[None, :].to(model.get_input_embeddings().weight.device)
    logits = model(input_ids=z, attention_mask=torch.ones_like(z)).logits[0, :-1]
    assert logits.shape == (len(ids) - 1, 65024) and logits.dtype == torch.bfloat16
    x, t, d = gather_evidence(logits, z[0, 1:])
    return outcome(x, t, d, ids[:-1].numpy(), check)


def sources(nts, panel, k):
    if k == "panel":
        return json.loads((panel / "unlabeled_inputs.json").read_text())
    return [x["generation"] for x in rows(nts, k)]


def run(a, model, tk):
    for part in a.split:
        docs = sources(a.nts, a.panel, part)
        assert len(docs) == dict(panel=5399, R_test=4000, H_test=8000)[part]
        base = a.output / part
        base.mkdir(exist_ok=True, parents=True)
        step = 48
        order = list(range(0, len(docs), step))
        for i in order[::-1] if a.reverse else order:
            j = min(len(docs), i + step)
            p = base / f"{i:05d}.npz"
            if p.exists():
                continue
            with p.with_suffix(".lock").open("a") as stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if p.exists():
                    continue
                start = time.monotonic()
                seq = [encode(tk, v) for v in docs[i:j]]
                got = np.stack([candidate(model, t, b == 0) for b, t in enumerate(seq)])
                ids = np.concatenate([x.numpy() for x in seq])
                offsets = np.r_[0, np.cumsum([len(x) for x in seq])]
                assert got.shape == (j - i, 7) and np.isfinite(got).all()
                tmp = p.with_suffix(".partial")
                with tmp.open("wb") as io:
                    np.savez(
                        io,
                        ids=ids,
                        offset=offsets,
                        scores=got,
                        index=np.arange(i, j),
                        seeds=SEEDS,
                        modes=CASES,
                    )
                with np.load(tmp, allow_pickle=False) as io:
                    np.testing.assert_array_equal(got, io["scores"])
                tmp.replace(p)
                print(
                    part,
                    i,
                    j,
                    round(time.monotonic() - start, 2),
                    round(torch.cuda.max_memory_allocated() / 2**20),
                    flush=True,
                )


def main():
    from extract import load

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("nts", "model", "panel", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--split", nargs="+", choices=COHORTS, default=COHORTS)
    p.add_argument("--cap-mib", type=int, default=14550)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--allow-verified-falcon-code", required=True, action="store_true")
    a = p.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expose a single GPU")
    free, total = torch.cuda.mem_get_info()
    if free / 2**20 < a.cap_mib + 600:
        raise RuntimeError("insufficient headroom")
    torch.cuda.set_per_process_memory_fraction(a.cap_mib * 2**20 / total, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tk = load(a.model)
    docs = sources(a.nts, a.panel, "R_dev")
    for i in [0, 2, 30, 3489]:
        ids = encode(tk, docs[i])
        s = candidate(model, ids, True)
        np.testing.assert_array_equal(s, candidate(model, ids, False))
        print("DEV", i, repr(float(s[0])), flush=True)
    run(a, model, tk)


if __name__ == "__main__":
    main()
