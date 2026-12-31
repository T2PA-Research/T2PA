"""Shared table formatting at ten TeX points."""

from pathlib import Path
import os
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("T2PA_RESULTS", HERE / "../results"))
TABLES = Path(
    os.environ.get(
        "T2PA_TABLES", Path(os.environ.get("T2PA_OUT", HERE.parent / "build")) / "tables"
    )
)
TASKS = ["R2", "H3", "H2", "H1"]
SET = {
    "R2": "RAID",
    "H3": "HART L3",
    "H2": "HART L2",
    "H1": "HART L1",
    "macro": "Task mean",
    "matched": "Matched",
    "parent": "Parents",
    "E_all": "EvoBench",
    "news_other": "Other news",
}
NAME = {
    "rpa": "T2PA",
    "r0": "NTS",
    "eq7": "NTS, joint",
    "meanstd": "NTS, float32",
    "entropy_native": "Entropy",
    "logp_native": "LogPPL",
    "rank_native": "Log-Rank",
    "lrr_bf16": "LRR",
    "irm": "IRM",
    "fast": "Fast-DetectGPT",
    "binoculars": "Binoculars",
    "temp07": "TempTest",
    "fastsame": "Fast-DetectGPT, base",
}
SEVEN = ["entropy_native", "logp_native", "rank_native", "lrr_bf16", "fast", "binoculars", "irm"]


def read(name):
    return pd.read_csv(DATA / (name + ".csv"), float_precision="round_trip")


def num(x, n=4):
    if not np.isfinite(x):
        raise ArithmeticError("nonfinite table entry")
    s = f"{x:.{n}f}"
    return s[1:] if s.startswith("0.") else s


def pc(x, n=1):
    if not np.isfinite(x):
        raise ArithmeticError("nonfinite table entry")
    return f"{100 * x:.{n}f}"


def gain(x, n=2):
    if not np.isfinite(x):
        raise ArithmeticError("nonfinite table entry")
    return f"${x:+.{n}f}$"


def plain(x, n=2):
    return gain(x, n).replace("+", "")


def interval(lo, hi):
    return f"$[{lo:.2f}, {hi:.2f}]$"


def row(*cells):
    return " & ".join(map(str, cells)) + r" \\"


def bold(s):
    return r"\textbf{" + str(s) + "}" if s else ""


def head(n, text, tone=""):
    tone = tone or {"HART L3": "lvlthree", "HART L2": "lvltwo", "HART L1": "lvlone"}.get(text, "")
    shade = rf"\cellcolor{{{tone}}}" if tone else ""
    label = bold(text)
    if n == 4 and any(word in text.lower() for word in ("development", "essays")):
        # Center the heading over four natural-width columns, including the last.
        label = r"\makebox[0pt][c]{" + label + "}"
    return rf"\multicolumn{{{n}}}{{@{{}}c@{{}}}}{{{shade}{label}}}"


def group(n, title, tone="tablegray"):
    return row(head(n, title, tone))


def rules(first, n, step):
    return "".join(
        rf"\cmidrule(lr){{{i}-{i + step - 1}}}" for i in range(first, first + n * step, step)
    )


def write(name, cols, body, sep=None):
    # Fill the natural column width. Figures and tables never use global scaling.
    lines = [
        r"\centering\tablefont\setlength{\tabcolsep}{0pt}",
        rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{cols}@{{}}}}",
        r"\toprule",
    ]
    header = True
    for line in body:
        if line.startswith(r"\midrule") or line.startswith(r"\multicolumn"):
            header = False
        if header and line.endswith(r"\\") and line[0] != " ":
            cells = line[:-2].strip().split(" & ")
            if len(cells) > 1:
                cells = [
                    bold(t)
                    if not t.startswith(("$", "\\"))
                    and (i == 0 or name in ["matched", "benchmark", "paired", "comparison"])
                    else t
                    for i, t in enumerate(cells)
                ]
                line = row(*cells)
        if line.startswith(r"\multicolumn") and r"\textit{" in line:
            namegroup = line.split(r"\textit{")[1].split("}")[0]
            n = int(line.split("{")[1].split("}")[0])
            line = group(n, namegroup)
            if lines[-1] == r"\midrule":
                lines.pop()
        if line.startswith("T2PA &"):
            line = line.replace("T2PA &", r"\textbf{T2PA} &", 1)
        if name in ("domains", "thresholds", "paired", "identity", "op_counts", "small"):
            for tag, tone in (
                ("HART L3", "lvlthree"),
                ("HART L2", "lvltwo"),
                ("HART L1", "lvlone"),
            ):
                if line.startswith(tag + " &"):
                    line = r"\cellcolor{" + tone + "}" + line
        lines.append(line)
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def best(cells, values, top):
    return [rf"\textbf{{{c}}}" if v == t else c for c, v, t in zip(cells, values, top)]
