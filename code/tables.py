"""Read the aggregate records. Shared by the consistency checks."""

from pathlib import Path
import pandas as pd

D = Path(__file__).resolve().parents[1] / "results"


def read(k):
    return pd.read_csv(D / (k + ".csv"), float_precision="round_trip")


def hist():
    t = pd.concat(
        [
            read("historical_all"),
            read("native_controls").query("method!='lrr_ratio'"),
            read("lrr_bf16"),
        ]
    )
    assert not t.duplicated(["task", "method", "domain"]).any()
    return t
