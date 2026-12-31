"""Shared access to the frozen aggregate records.

Machine keys in the records predate the final method names:
    rpa -> T2PA,  r0 -> NTS (released code).
"""

from pathlib import Path
import os
import pandas as pd

HERE = Path(__file__).resolve().parent


def _first(*options):
    for p in options:
        if p.is_dir():
            return p
    raise FileNotFoundError(options)


# Defaults work in the release tree. The environment variables override them.
MAIN = (
    Path(os.environ["T2PA_RESULTS"])
    if "T2PA_RESULTS" in os.environ
    else _first(HERE.parent / "results")
)
FOLLOW = (
    Path(os.environ["T2PA_FOLLOWUP"])
    if "T2PA_FOLLOWUP" in os.environ
    else _first(MAIN / "followup")
)
OUT = Path(os.environ.get("T2PA_OUT", HERE.parent / "build"))
TASKS = ["R2", "H3", "H2", "H1"]
TASK = {
    "R2": "RAID",
    "H3": "HART L3",
    "H2": "HART L2",
    "H1": "HART L1",
    "macro": "Mean",
    "matched": "Matched",
    "parent": "Parents",
    "E_all": "EvoBench",
}
NAME = {
    "entropy_native": "Entropy",
    "logp_native": "LogPPL",
    "rank_native": "Log-Rank",
    "lrr_bf16": r"LRR$^{\ast}$",
    "lrr_native": r"LRR, float mean",
    "fast": r"Fast-DetectGPT$^{\dagger}$",
    "binoculars": r"Binoculars$^{\dagger}$",
    "irm": r"IRM$^{\dagger}$",
    "fastsame": "Fast, one model",
    "temp07": "TempTest",
    "self_repeat": "Repeat",
    "r0": "NTS",
    "meanstd": "NTS, float32",
    "eq7": "NTS, joint",
    "rpa": "T2PA",
    "forward": "Forward only",
    "reverse": "Reverse only",
}
SEVEN = ["entropy_native", "logp_native", "rank_native", "lrr_bf16", "fast", "binoculars", "irm"]


def main(key):
    return pd.read_csv(MAIN / f"{key}.csv")


def follow(key):
    return pd.read_csv(FOLLOW / f"{key}.csv")


def one(frame, **where):
    for k, v in where.items():
        frame = frame[frame[k] == v]
    if len(frame) != 1:
        raise KeyError((where, len(frame)))
    return frame.iloc[0]
