# T2PA: Token-to-Prefix Assignment

Code and aggregate results for *T2PA: Detecting Machine-Generated Text with Token-to-Prefix Assignment*.

T2PA scores one passage with one pass of a frozen causal language model. For every token type it normalizes the predicted probabilities across the prefixes of the passage, compares the result with the positions the type occupies, and adds this reverse evidence to a temperature-based forward score. No detector weights are trained.

## Rebuilding this version

The comparison covers formally published methods and the paper's own diagnostic controls. The tables and plots read the retained aggregate rows at their stored precision. No text, individual score, model weight or private path is required to regenerate the displays. The original timings were measured on a shared device in a larger interleaved run. A fresh run times only the methods shown here, so scheduling and absolute latency may differ.


## Quick check

No model, GPU or text is needed.

~~~bash
pip install -r requirements.txt
export PYTHONPATH="$PWD/code" PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s code/tests
python code/verify.py --files
python code/check_followup.py
python graphics/make_tables.py
python graphics/make_figures.py   # needs Times New Roman, or set T2PA_FONT
~~~

## Score a text

~~~python
import torch
from assignment import score_logits
from detectors import encode

model.eval()
with torch.inference_mode():
    x = encode(tokenizer, passage).to(model.get_input_embeddings().weight.device)
    z = model(input_ids=x[None, :], attention_mask=torch.ones_like(x[None, :])).logits
    value = score_logits(z[0, :-1], x[1:])
~~~

Use one unpadded sequence of at most 512 tokens. For the four calibrated Falcon-7B tasks, compare the value with the row `rpa` in `results/cuts.csv`. Scores equal to the threshold count as positive. Another evaluator, language or population needs its own calibration.

## Names

The code and records keep their original machine keys.

| Key | Name in the paper |
| --- | --- |
| `rpa` | T2PA (earlier working name: Reverse Prefix Assignment, RPA) |
| `r0`, `meanstd`, `eq7` | NTS as released, in float32, and with joint variance |
| `free`, `frequency` | Free and equal-count permutation |
| `R2`, `H3`, `H2`, `H1` | RAID and HART levels 3, 2 and 1 |
| `matched`, `parent` | The two views of the 1,483 additional sources |

## Contents

- `code/assignment.py`: the detector. `code/tests/`: data-free tests.
- `code/`: extraction, baselines, resampling and follow-up studies. See `REPRODUCIBILITY.md`.
- `results/`: aggregates of the main study. `results/followup/`: token permutations, seven baselines on the additional sources, second evaluator, and a post hoc sensitivity with equal weight for RAID and HART (`equal_corpora.csv`).
- `protocols/`: frozen settings, sample description, pinned sources.
- `graphics/`: editable scripts for every table and figure.
- `docs/EVALUATORS.md`: evaluator snapshots.

## What the results do and do not show

T2PA improves mean AUROC over NTS by 5.39 points on the four original tasks and by 2.33 points on the additional matched sources. With equal weight for RAID and HART, the gain over NTS is 4.62 points. With the smaller evaluator, the gain on matched texts falls to 0.65 points and the F1 interval spans zero. At a threshold with 5% development false positives, T2PA flags 20 of 91 human TOEFL essays. Do not use these scores to judge a person.

The package contains no input texts, per-text scores, identifiers, logs or model weights. See `NOTICE.md` for third-party material.
