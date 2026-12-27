"""Companion controls on the same unpadded prefix sequence."""

import numpy as np
from thermal import GAP
from rank_contrast import score_many as score_crc


def controls(x, ptr):
    o = np.asarray(ptr)
    L = np.diff(o)

    def avg(a):
        return np.add.reduceat(a, o[:-1], dtype=np.float64) / L

    e = x["edelta"].astype(float)
    v = x["var"].astype(float)
    r = x["z"].astype(float) - x["mu"]
    mean = avg(e)
    den = np.sqrt(v)
    num = np.abs(avg(x["lowlogp"].astype(float) - x["hilogp"])) - mean
    sd = GAP * avg(den)
    joint = np.sqrt(GAP**2 * avg(v) + avg((e - np.repeat(mean, L)) ** 2))
    assert np.all(sd > 0) and np.all(joint > 0)
    rank = avg(np.log(x["rank_min"].astype(float) + 0.5 * (x["ties"] - 1)))
    lp = avg(x["logp"])
    assert np.all(rank > 0)
    return dict(
        crc=score_crc(x, o),
        meanstd=num / sd,
        eq7=num / joint,
        fastsame=avg(r) * np.sqrt(L / avg(v)),
        avglogp=lp,
        negentropy=-avg(x["entropy"]),
        neglogrank=-rank,
        lrr_mid=-lp / rank,
        temp07=avg(x["logp"].astype(float) - x["lowlogp"]),
    )
