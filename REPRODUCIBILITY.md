# Reproducing Token-to-Prefix Assignment (T2PA)

Machine keys in code and CSV files predate the final names: `rpa` is T2PA, `r0` is the released NTS code.

## 1. Audit before computing predictions

Use Python 3.11, a private output directory on an authorized compute server and the packages in requirements.txt. Measurements used PyTorch 2.6.0 with CUDA 12.4 and a shared four-card RTX 3090 host. The main scorer runs one text at a time. The native dual-model controls use two cards simultaneously. Set GPU_ONE and GPU_TWO to valid assignments of one and two devices before executing the GPU sections. A scheduler's allocation takes precedence. The CPU checks require no model.

~~~bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/code"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m unittest discover -s code/tests -v
python code/verify.py --files
python code/check_followup.py
~~~

Run these checks on the distributed tree before regenerating anything. They validate the released bytes, source-level denominators, score signs, counts, post-selection comparisons and a set of mathematical identities. They do not perform a model pass. The original research used verified cached moments and independent re-extraction for selected comparisons. For a full replay on a different system use the following steps. Never modify the measured artifact to absorb a discrepancy. Work in a fresh copy.

## 2. Public inputs and provenance

`protocols/assets.json` records source revisions and content identifiers. The inputs are [NTS](https://github.com/Shixuan-Ma/NTS/tree/0ddf18ef50f352c9c996d9fe68c9895da34914ca), [Liang et al.'s negative cohorts](https://github.com/Weixin-Liang/ChatGPT-Detector-Bias/tree/1d05ed8242d4694a0ed7b73a79c52be8864470f9), and the snapshots described in `docs/EVALUATORS.md`. NTS's cited repository revision had no standalone license file. Retrieve third-party inputs from their original sources, observe their terms and do not redistribute the original datasets or third-party code as part of this project.

Set `WORK` to a fresh private directory on the research server, and `ASSETS` to the parent of the authorized public snapshots. A compact server-only acquisition example follows for an empty assets directory. Skip acquisition if these exact snapshots are already present. The program reads only the pinned files.

```bash
: "${WORK:?Set WORK to a private server directory}"
: "${ASSETS:?Set ASSETS to the server asset directory}"
export WORK ASSETS
mkdir -p "$WORK" "$ASSETS"
export HF_HOME="$WORK/hf" MPLCONFIGDIR="$WORK/mpl" XDG_CACHE_HOME="$WORK/cache"
python - <<'PY'
from pathlib import Path
import json, os, subprocess
from huggingface_hub import snapshot_download
assets = Path(os.environ['ASSETS'])
index = json.loads(Path('protocols/assets.json').read_text())
for tag, spec in index['repositories'].items():
    if tag == 'style':
        continue
    root = assets / tag
    if not root.exists():
        subprocess.run(['git','clone','--filter=blob:none','--no-checkout',
                        spec['repository']+'.git',str(root)],check=True)
        subprocess.run(['git','-C',str(root),'restore','--source',spec['revision'],
                        '--staged','--worktree','--',*spec['files']],check=True)
for tag, spec in index['models'].items():
    snapshot_download(spec['model'], revision=spec['revision'],
                      allow_patterns=list(spec['files']),local_dir=assets/tag)
PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python code/check_assets.py --nts "$ASSETS/nts" --essays "$ASSETS/essays" \
  --falcon "$ASSETS/falcon" \
  --instruct "$ASSETS/instruct" --q05 "$ASSETS/q05"
```

The main score uses the archived Falcon implementation from its pinned local snapshot. Review the original repository modules and the local model implementation before allowing that code to run. The flag `--allow-verified-falcon-code` explicitly opts into that implementation. Do not substitute native Transformer weights, a different tokenizer, or an instruction model for this run. No hosted inference or annotator is involved. Existing texts attributed to commercial models are read from the public data.

The raw file for the additional paired sample is public [RAID train.csv](https://huggingface.co/datasets/liamdugan/raid/tree/865cac74188466cb0c3b7574a10204007b57a459). Obtain that exact file in the server asset directory. The sampling program verifies its 11,779,491,051-byte length and SHA-256 fingerprint. Its two streaming passes check the source relation and retain an eligibility sample. The command below uses only the specified file if missing. It does not contact a detector service.

~~~bash
test -n "$ASSETS" && test -n "$WORK"
if [ ! -f "$ASSETS/raid/train.csv" ]; then
  HF_HUB_OFFLINE=0 python - <<'PY'
from huggingface_hub import hf_hub_download
import os
from pathlib import Path
hf_hub_download(repo_id="liamdugan/raid",repo_type="dataset",filename="train.csv",
                revision="865cac74188466cb0c3b7574a10204007b57a459",
                local_dir=Path(os.environ["ASSETS"])/"raid")
PY
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
~~~

## 3. Reconstruct the additional sample

~~~bash
python code/build_panel.py --nts "$ASSETS/nts" --essays "$ASSETS/essays" \
  --train "$ASSETS/raid/train.csv" --model "$ASSETS/falcon" --output "$WORK/cohort"
export PANEL="$WORK/cohort/panel" LOOKUP="$WORK/cohort/index/family_lookup.csv"
~~~

The builder starts from the upstream training file, checks the historical lookup against its identifiers, reconstructs the 1,264 earlier source allocations and excludes them. It takes the first of four ordered parts per domain from the remaining 5,920 components. The 1,483 surviving pairs and their parents yield 5,932 observations. The 5,399 unique Falcon sequences are evaluated in a fixed permutation and mapped back to every role. Do not collapse pairs across the two views when computing the reported quantities. A separate source reconstruction reproduced the entire lookup and the retained sequence arrays exactly. Counts and exclusions must match protocols/sample.json.

## 4. Compute new scores

~~~bash
test -n "$GPU_ONE" && test -n "$GPU_TWO"
CUDA_VISIBLE_DEVICES="$GPU_ONE" python code/extract.py \
  --nts "$ASSETS/nts" --model "$ASSETS/falcon" --allow-verified-falcon-code \
  --panel "$PANEL" --output "$WORK/traces"
CUDA_VISIBLE_DEVICES="$GPU_TWO" python code/dual.py --nts "$ASSETS/nts" \
  --base "$ASSETS/falcon" --instruct "$ASSETS/instruct" \
  --output "$WORK/dual" --evo
~~~

Each score uses exactly one text. T2PA gathers the original prefix rows at the sorted unique target token IDs, normalizes over positions and combines the assignments with the forward location score. It uses one pass of the pinned base model. The common extractor checks alignment against an occurrence-by-occurrence calculation and retains the detector scores, axes and token indices in the private working tree. Use a separate working tree if any code, checkpoint, token index or numerical setting changes. Reusing a partial block is valid only within the same run. Matcher logic is independent of model scores.

## 5. Recalculate all main measurements

~~~bash
python code/historical.py --nts "$ASSETS/nts" --cache "$WORK/traces" \
  --dual "$WORK/dual" --lookup "$LOOKUP" --output "$WORK/historical"
python code/replay_check.py historical "$WORK/historical"
python code/panel_review.py --nts "$ASSETS/nts" --cache "$WORK/traces" \
  --dual "$WORK/dual" --historical "$WORK/historical" \
  --panel "$PANEL" --output "$WORK/matched"
python code/replay_check.py panel "$WORK/matched"
python code/transfer.py --nts "$ASSETS/nts" --cache "$WORK/traces" \
  --dual "$WORK/dual" --cuts "$WORK/historical/cuts.csv" --output "$WORK/transfer"
python code/replay_check.py transfer "$WORK/transfer"
python code/uncertainty.py --nts "$ASSETS/nts" --cache "$WORK/traces" \
  --lookup "$LOOKUP" --panel "$PANEL" --cuts "$WORK/historical/cuts.csv" \
  --output "$WORK/bands"
python code/replay_check.py uncertainty "$WORK/bands"
~~~

Use the unmodified original splits when comparing the 42 distinct displayed values, of which 25 belong to the primary tables. The bootstrap uses 4,096 paired draws with common weights and fixed thresholds. For RAID the sampling units are the upstream source identifiers, never the individual attacks. HART uses family groups joined by exact duplicate inputs. The supplementary restriction removes all 892 shared sources from both RAID splits and recalibrates. No original test label may influence score design or thresholds. The new matched view is the independent comparison. The parent view, transfer cohorts and supplementary simultaneous intervals each answer separate questions. No test data inform a cut. The numeric audit compares two float64 memory orders on the original design subset. Using contiguous arrays for the portable replay can change the very last digits of a threshold, with no observed decision changes. The two implementations were compared on the 25 entries of each development check, the original endpoints, all matched outcomes and the confidence intervals.

## 6. All seven original zero-shot baselines

~~~bash
CUDA_VISIBLE_DEVICES="$GPU_ONE" python code/original_controls.py \
  --nts "$ASSETS/nts" --base "$ASSETS/falcon" --instruct "$ASSETS/instruct" \
  --output "$WORK/native"
python code/replay_check.py additional "$WORK/native"
~~~

Read results/extended_provenance.csv as an audit, not a source of predicted labels. The NTS, Fast-DetectGPT and Binoculars fields originate in the separate English replay. The additional procedure recomputes the other five detector rows. The reference implementations use model-specific precision and ordinal ranks under the framework sort. The following fields distinguish the stages.

| Column | Interpretation |
| --- | --- |
| printed | Numeric entry in Tables 1, 2, 9 or 10 of Ma et al. |
| author_log | Value in the original release's archived report. The column author_record identifies the file. |
| measured | Earlier implementation measurements. Some used stable logits or midranks. IRM was absent from this earlier set. |
| native_value | Supplementary comparison using the native model loader, including the first LRR reconstruction with mask-reduced LogPPL. |
| replay_value | Expanded replay, including the bfloat16 mean in the LRR helper. |
| distinct_entry | True for 336 unique method and endpoint pairs. The other 64 are repeated pooled entries. |

The released LRR method calls a missing helper. The separately published [Fast-DetectGPT implementation of DetectLLM](https://github.com/baoguangsheng/fast-detect-gpt/blob/main/scripts/detect_llm.py) averages the observed log probabilities in the original dtype. We supplied that function to one instance of the released detector and reran on the original model logits. All 24,000 ratios agreed with a separate cache-based diagnostic. The masked calculation and this one give 29 and 42 matches to the displayed author logs, respectively. The original source of the absent helper is unknown. The seven external controls and NTS reproduce 336 of 336 logged values at display precision, with 292 of 336 matching the printed tables. Filter distinct entries before counting. Individual scores, signs, thresholds and sample-level computations determine the metrics and intervals. The supervised classifier study in the source paper lies outside this zero-shot comparison.

## 7. Timing and human cohorts

~~~bash
CUDA_VISIBLE_DEVICES="$GPU_ONE" python code/timing.py --nts "$ASSETS/nts" \
  --model "$ASSETS/falcon" --allow-verified-falcon-code \
  --output "$WORK/time" --cohorts "$ASSETS/essays"
python code/human.py --nts "$ASSETS/nts" --dev "$WORK/traces" \
  --human "$WORK/time/human_scores.csv" --output "$WORK/time/human_risk.csv"
python code/replay_check.py human "$WORK/time"
~~~

Timing measures a single text after warm-up. GPU scheduling, software versions and memory pressure can change latency. A seed cannot guarantee bitwise results on other hardware. Strict comparisons here describe the original measurement environment. If checks fail, report the changed sample counts, directions, thresholds, inputs, tie convention, affected metrics and environment. Keep the new outputs separately.

## 8. Follow-up studies

Three studies were run after the main comparison with the detector unchanged. They cover the seven published baselines on the additional sources, a second evaluator, and a permutation of token identities. None of them selects a model or alters a main result. Their aggregates are in `results/followup/`. The same folder holds `equal_corpora.csv`, a post hoc sensitivity that weights RAID by one half and each HART task by one sixth within the 4,096 paired draws of the primary comparison. `code/check_followup.py` checks its point estimates without any data, and `code/check_equal_corpora.py` recomputes the estimates and intervals from recreated scores, as described at the end of this section.

The second evaluator tokenizes the full original strings. The permutation keeps the entries of the preceding and of the true next token, permutes the other observed types within each row, and compares free permutations with ones restricted to equal occurrence counts. Scores from three random streams are averaged. The report verifies every unmodified score before it accepts a run.

~~~bash
CUDA_VISIBLE_DEVICES="$GPU_TWO" python code/panel_controls.py --nts "$ASSETS/nts" \
  --base "$ASSETS/falcon" --instruct "$ASSETS/instruct" --inputs "$PANEL" \
  --output "$WORK/paired_controls"
python code/comparison_panel.py --nts "$ASSETS/nts" --panel "$PANEL" \
  --cache "$WORK/traces" --extra "$WORK/paired_controls/all.csv" \
  --dev "$WORK/native/R_dev.csv" --dual "$WORK/dual" \
  --cuts "$WORK/historical/cuts.csv" --output "$WORK/comparisons"
python code/replay_check.py panel_controls "$WORK/comparisons"
CUDA_VISIBLE_DEVICES="$GPU_ONE" python code/alternate.py --nts "$ASSETS/nts" \
  --model "$ASSETS/q05" --panel "$PANEL" --essays "$ASSETS/essays" \
  --output "$WORK/q05"
python code/alternate_summary.py --nts "$ASSETS/nts" --cache "$WORK/q05" \
  --essays "$ASSETS/essays" --panel "$PANEL" --lookup "$LOOKUP" --output "$WORK/small"
python code/replay_check.py alternate "$WORK/small"
CUDA_VISIBLE_DEVICES="$GPU_ONE" python code/randomize.py --nts "$ASSETS/nts" \
  --model "$ASSETS/falcon" --allow-verified-falcon-code --panel "$PANEL" \
  --output "$WORK/randomized"
python code/identity_check.py --nts "$ASSETS/nts" --cache "$WORK/traces" \
  --panel "$PANEL" --lookup "$LOOKUP" --cuts "$WORK/historical/cuts.csv" \
  --randomized "$WORK/randomized" --output "$WORK/identity"
python code/replay_check.py identity "$WORK/identity"
~~~

### Equal weight for RAID and HART

This check runs on the CPU and needs no model, panel or dual-model scores. It reads three inputs:

- `$ASSETS/nts`: the pinned benchmark files `raid.{dev,test}.json` and `{essay,arxiv,writing,news}.{dev,test}.json` under `datasets/benchmark`.
- `$WORK/traces` from Section 4, as used in Section 5: `R_test.csv` and `H_test.csv` with the columns `rpa`, `r0` and `forward`, and the four files `{R_dev,R_test,H_dev,H_test}_tokens.npz`.
- `$LOOKUP`: the source lookup from Section 3.

~~~bash
python code/check_equal_corpora.py --nts "$ASSETS/nts" --cache "$WORK/traces" --lookup "$LOOKUP"
~~~

It uses the committed `results/cuts.csv` and the primary seed and 4,096 paired draws. It first requires agreement with the 20 matching rows of `results/historical_intervals.csv`, then compares the two reweighted rows with `results/followup/equal_corpora.csv` to the ten stored decimals. It writes no files and stops at the first disagreement.

## 9. Rebuild the paper displays

From the archive root, run these commands after the integrity check.

~~~bash
python graphics/verify.py
python graphics/make_tables.py
python graphics/make_figures.py
python graphics/inspect_figures.py
~~~

The build writes 33 LaTeX tables and 10 PDF figures into `build/`. Use `T2PA_OUT` to set a different root or `T2PA_FIGURES` and `T2PA_TABLES` for separate output folders. `T2PA_RESULTS` and `T2PA_FOLLOWUP` select input records. For a font outside the system search path, set `T2PA_FONT` to the regular Times New Roman TrueType file. The font is not bundled.

The CPU path uses the archived aggregates and the reduced numerical example from a RAID development passage. See [the display guide](graphics/README.md) for the individual inputs, detector keys and optional re-extraction commands.

## Scope of the review package

This is an export of the recorded comparisons. The descriptive note in `protocols/comparison.json` refers to this subset. The frozen criteria, candidate settings, splits and decisions are unchanged. The timing summaries retain the original measurements. The timing utility now runs the two reported methods.
