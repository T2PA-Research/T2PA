"""One six-token window and sufficient statistics for a RAID development illustration."""

from pathlib import Path
import json, os, sys, csv
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import assignment as core

SOURCE = HERE / "data" / "recipe.json"
W = 453.54
H = 200.0


def excerpt(words, q, x, score_value, begin=173):
    """Reduce the passage without exporting the passage, its ID or its model states."""
    params = core.Parameters()
    rows = np.arange(begin - 1, begin + 4)
    which = q["inverse"][rows]
    assert which[-1] == which[0] and len(set(which[:-1])) == 4
    w = int(which[0])
    chosen = np.flatnonzero(q["inverse"] == w)
    np.testing.assert_array_equal(chosen, rows[[0, 4]])
    weights = q["count"] * (params.attention_floor + q["forward_entropy"])
    credit = np.maximum(-params.abstain, params.slack * q["slack"] - q["divergence"])
    rest = np.arange(weights.size) != w
    logp = q["logq"][:, w]
    other = np.ones(logp.size, bool)
    other[chosen] = False
    window = [s.strip() for s in words[begin - 1 : begin + 5]]
    assert len(window) == 6
    return dict(
        window=window,
        first=int(begin),
        counts=q["count"][q["inverse"][begin - 2 : begin + 4]].astype(int).tolist(),
        prefixes=len(logp),
        types=len(weights),
        observed_columns=np.exp(q["ell"][np.ix_(rows, which[:-1])]).tolist(),
        other_p=float(np.exp(q["ell"][other, w]).sum()),
        other_entropy=float(-np.dot(np.exp(logp[other]), logp[other])),
        mean_h=float(q["forward_entropy"][w]),
        other_weight=float(weights[rest].sum()),
        other_numerator=float(np.dot(weights[rest], credit[rest])),
        centered=float(np.mean(np.asarray(x["z"], float) - x["mu"])),
        expected_delta=float(np.mean(x["edelta"], dtype=np.float64)),
        variance=float(np.mean(x["var"], dtype=np.float64)),
        score=float(score_value),
    )


def replay():
    doc = json.loads(SOURCE.read_text())
    p = np.array(doc["observed_columns"], float)
    assert p.shape == (5, 4) and (p > 0).all() and (p.sum(axis=1) <= 1 + 1e-6).all()
    assert doc["window"][1] == doc["window"][-1] and len(set(doc["window"][1:5])) == 4
    rules = core.Parameters()
    pv = np.array([p[0, 0], p[-1, 0], doc["other_p"]])
    total = pv.sum()
    q = pv / total
    u = np.array([0.5, 0.5, 0.0])
    Hq = doc["other_entropy"] - np.dot(q[:2], np.log(q[:2]))
    C = Hq - np.log(2)
    D = np.mean(np.log(0.5 / q[:2]))
    g = max(-rules.abstain, rules.slack * C - D)
    a = 2 * (rules.attention_floor + doc["mean_h"])
    top = doc["other_numerator"] + a * g
    weight = doc["other_weight"] + a
    A = top / weight
    dep = rules.strength * core.power(A)
    mean_delta = doc["centered"] * core.GAP + doc["expected_delta"]
    L = (abs(mean_delta) - doc["expected_delta"]) / core.GAP
    scale = doc["variance"] ** 0.5
    s = (L + dep) / scale
    np.testing.assert_allclose(s, doc["score"], atol=1e-10, rtol=0)
    results = Path(os.environ.get("T2PA_RESULTS", HERE.parent / "results"))
    with (results / "cuts.csv").open() as file:
        (r,) = [
            row for row in csv.DictReader(file) if row["method"] == "rpa" and row["task"] == "R2"
        ]
    assert int(r["sign"]) == 1
    cut = float(r["cut"])
    return dict(
        doc=doc,
        p=p,
        pv=pv,
        total=total,
        q=q,
        u=u,
        Hq=Hq,
        C=C,
        D=D,
        g=g,
        a=a,
        top=top,
        weight=weight,
        A=A,
        dep=dep,
        L=L,
        scale=scale,
        s=s,
        cut=cut,
        flag=s >= cut,
    )


def rebuild(nts, model):
    """Optional re-extraction with local data and user-verified model code."""
    import torch
    from benchmark import rows
    from detectors import encode
    from extract import load

    model, tk = load(model)
    doc = json.loads(SOURCE.read_text())
    begin = doc["first"]
    eligible = []
    for r in rows(nts, "R_dev"):
        if r["domain"] != "recipes" or not r["content_source"].startswith("machine"):
            continue
        ids = encode(tk, r["generation"])
        if len(ids) != doc["prefixes"] + 1:
            continue
        words = [tk.decode([int(v)]) for v in ids]
        if [s.strip() for s in words[begin - 1 : begin + 5]] == doc["window"]:
            eligible.append((ids, words))
    ((seq, words),) = eligible
    with torch.inference_mode():
        inp = seq[None].to(model.get_input_embeddings().weight.device)
        z = model(input_ids=inp, attention_mask=torch.ones_like(inp)).logits[0, :-1]
        assert z.dtype == torch.bfloat16
        x, t, d = core.gather_evidence(z, inp[0, 1:])
        q = core.posterior(x, t, d["logz"], d["entropy"])
        val = core.score(q, d)[0]
        return excerpt(words, q, d, val["rpa"], begin)


def values():
    v = replay()
    d = v["doc"]
    form = lambda value, n=3: f"{value:.{n}f}".lstrip("0") or "0"
    header = d["first"]
    t = dict(
        raid=f"{d['prefixes'] + 1} tokens",
        forward=f"L = {form(v['L'], 4)}",
        rows=f"All {d['prefixes']} rows",
        divide=f"÷ {form(v['total'], 4)}",
        rest=f"Other {d['prefixes'] - 2} prefixes",
        rem=form(v["pv"][2]),
        C="C = " + form(v["C"]),
        D="D = " + form(v["D"]),
        g="g = " + form(v["g"]),
        weight="a = " + form(v["a"]),
        other=f"{d['types'] - 1} other types",
        count=f"Weighted mean · {d['types']} types",
        A=f"A = {v['top']:.2f}/{v['weight']:.1f} = {form(v['A'], 4)}",
        signed=f"γ√A = {form(v['dep'], 4)}",
        total=f"{form(v['L'] + v['dep'], 4)}",
        sigma="Scale " + form(v["scale"]),
        score=f"s = {form(v['s'], 4)}",
        cut=f"Cut {form(v['cut'], 4)}",
        choice="Machine" if v["flag"] else "Human",
        other_sum=f"Σ ag = {d['other_numerator']:.3f}",
        other_a=f"Σ a = {d['other_weight']:.2f}",
    )
    for i, word in enumerate(d["window"]):
        t[f"token{i}"] = word
    for i, word in enumerate(d["window"][1:5]):
        t[f"type{i}"] = word
    for i in range(5):
        t[f"id{i}"] = str(header + i)
    for (i, j), value in np.ndenumerate(v["p"]):
        if value >= 0.001:
            t[f"p{i}_{j}"] = form(value)
    for i in range(3):
        t[f"q{i}"] = form(v["q"][i])
        t[f"u{i}"] = form(v["u"][i]) if i < 2 else "0"
    return t, v


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nts", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--allow-verified-falcon-code", action="store_true")
    a = p.parse_args()
    if any(vars(a).values()):
        if not all(vars(a).values()):
            p.error("Re-extraction requires all four arguments")
        result = rebuild(a.nts, a.model)
        with a.output.open("x") as f:
            json.dump(result, f, indent=2)
    print({k: v for k, v in replay().items() if k != "doc"})
