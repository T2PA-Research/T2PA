# T2PA: Token-to-Prefix Assignment

Code and aggregate results for *T2PA: Detecting Machine-Generated Text with Token-to-Prefix Assignment*.

T2PA scores one passage with one pass of a frozen causal language model. For every token type it normalizes the predicted probabilities across the prefixes of the passage, compares the result with the positions the type occupies, and adds this reverse evidence to a temperature-based forward score. No detector weights are trained.

## Rebuilding this version

All 10 figures and 33 tables can be rebuilt on a CPU from this archive. They use the original evaluation records, the published values explicitly marked as reported, and a six-token illustration from a generated RAID development recipe. See the [display guide](graphics/README.md), [editable Figure 2](graphics/art/fig2_assignment.drawio) and [vector preview](graphics/art/fig2_assignment.svg).

For a worked example, run `python graphics/example.py`. It follows the two occurrences of *it* from the recipe through the full-passage score. The other displays use aggregate counts of paired changes, type frequencies and distances to the fixed cutoffs. They can be rebuilt without the original passages.

The comparison includes formally published methods and diagnostic controls for this study. The original timings were measured on a shared device in a larger interleaved run. A fresh run times only the methods shown here, so scheduling and absolute latency may differ.


## Quick check

These checks use the packaged records and need no model or separate corpus. Use Python 3.11 and an installed regular Times New Roman font for the figures.

~~~bash
pip install -r requirements.txt
export PYTHONPATH="$PWD/code" PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s code/tests
python code/verify.py --files
python code/check_followup.py
python graphics/verify.py
python graphics/make_tables.py
python graphics/make_figures.py
python graphics/inspect_figures.py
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

Under matched operations, T2PA has the highest AUROC in eight of eight domains, three of eleven generator groups and eight of twelve operation groups. On synonym replacement it ranks ninth. These are descriptive comparisons of 12 configurations on the same 1,483 pairs.

## Reading Figure 2

The words *let it cool and store it* illustrate the five predictions after *let*. The two occurrences of *it* receive 0.4962 and 0.4652 of the column mass. The other 184 prefixes share 0.0386. The full 187-token recipe gives 101 distinct target types and a score of 0.1851 at the RAID F1 cutoff of 0.0047. Run `python graphics/example.py` to check this calculation.

The archive includes the displayed excerpt and its reduced statistics. Complete passages, record identifiers, lists of per-passage scores, internal logs and model weights are excluded. See `NOTICE.md` for third-party material.
