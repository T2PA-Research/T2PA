# Rebuilding the T2PA figures and tables

Use a fresh copy of this package. Run the [integrity and CPU checks](../README.md#quick-check) from the archive root with Python 3.11 and the pinned requirements. For a single figure, run, for example, `python graphics/make_figures.py 2`. The drawing programs need the regular Times New Roman TrueType font. Set `T2PA_FONT` to its path if it is not installed under its family name. The archive contains no font files.

The PDF figures use the final ACL column width (218.27 bp) or text width (453.54 bp) with 10.4–10.6 bp regular labels. `inspect_figures.py` checks their physical dimensions, fonts, vector paths, text bounds and the 35 paired endpoints. The 10 pt tables use the unscaled ACL layout from the manuscript. `T2PA_OUT` sets the output root. The LaTeX source package supplies the table header colors and font command.

## Display inputs

| Figure | What is plotted | Inputs and scope |
| --- | --- | --- |
| 1 | Exchanging two alternatives | A constructed four-word example, *we let it cool*. `primary_figures.matrices` holds the probability of every observed token fixed. `verify.py` checks the scores against the detector. |
| 2 | One RAID recipe | `data/recipe.json`, `example.py`, `cuts` and the editable drawing in `art/`. The illustrated window comes from the development split. The final decision uses the full passage. |
| 3 | Domains and comparison groups | `simultaneous`, `historical_all`, `native_controls`, `lrr_bf16` and `data/panel_comparisons.csv`. The original and matched bands cover separate endpoint families. Every matched rank compares all twelve configurations within the group. |
| 4 | Shuffling alternative token identities | `data/recipe.json` identifies permitted exchanges. `followup/identity_ci`, `historical_all` and `new_aggregate` give measured losses and the intact gain over the forward score. Paired intervals apply to the losses. |
| 5 | Following the same pair across edits | `data/edit_changes.csv` counts orders lost and recovered in 2,000 families. `origin_contrasts` provides the overlapping component checks. Table 15 also includes the two-model controls. |
| 6 | Two decision rules | `data/panel_comparisons.csv`, `data/panel_policy.csv` and `human_risk`. Each method brings its own RAID development thresholds to the same matched sources and essay cohorts. |
| 7 | Where reverse evidence comes from | `data/type_joint.csv` covers all 234,839 passage–type observations in the three RAID design folds. `data/type_strata.csv` gives exact regime counts and contributions. The mean of each contribution includes passages where the corresponding count group is absent. |
| 8 | Same-source changes | `data/operation_pairs.csv` uses the matched operation to group both the parent and matched views. Tables 26 and 27 follow the figure order. The four rows with the largest loss counts are a descriptive grouping. `data/panel_comparisons.csv` supplies the twelve-way comparisons by decoding and repetition penalty. |
| 9 | EvoBench at the RAID threshold | `transfer` supplies the unbinned AUROCs and exact decisions. The mirrored distributions group adjacent hundredths from `data/threshold_bins.csv` with zero at the cutoff. Each class has 150 texts within each domain and generator. |
| 10 | English cutoffs on multilingual news | `transfer_ci` compares T2PA with NTS. `data/threshold_bins.csv` gives the share of each L3 class at or above each displayed margin. `historical_all` and `transfer` supply exact denominators and error counts. |

Unqualified stems refer to CSV files under `results/`. The detector keys `rpa`, `r0` and `eq7` identify T2PA, the released NTS score and its joint-variance variant. `fast` uses two models and `fastsame` uses one. `registry.py` lists all twelve configurations. The independent source unit for the additional sample is a human/generated pair. The matched and parent views share these units. Ranks and margins compare unrounded measurements under the same protocol. Study-specific diagnostics and methods from published work appear in separate groups where needed.

## What the worked example retains

The first displayed token, *let*, is context. The six entries of `counts` are passage counts for the six displayed token occurrences. Repeated *it* entries refer to the same type. Rows 173–177 predict *it cool and store it*. The 5 × 4 matrix is a slice of the 186 × 101 observed-column matrix. Probability mass outside the four displayed columns is omitted. Two rows correspond to actual occurrences of *it*. The remaining 184 rows enter the column normalizer and entropy individually. In particular, `other_entropy` is their summed entropy contribution before grouping. Combining the displayed type with the other 100 types uses `other_numerator` and `other_weight`. The forward term uses the mean centered logit, the expected temperature difference and the mean conditional logit variance over all 186 rows. `example.replay` verifies the result against the stored full-passage score and reads the development cutoff.

The [draw.io source](art/fig2_assignment.drawio) has editable labels, grouped shapes and attached connectors. The [SVG](art/fig2_assignment.svg) is the print master. `pipeline.py` checks measured text, observed cells, ribbon widths, probability shading and decision markers before writing the vector PDF. The fixed artwork represents this one passage. Run `python graphics/pipeline.py --drawio recipe.drawio` to export a separate editable copy. All five frames use absolute SVG coordinates so repeated exports preserve their alignment.

## How to read the reductions

- In Figure 3, the worst rank and the minimum AUROC margin can occur on different generators. The Case column identifies the stratum with the minimum margin. Rank counts configurations ahead of T2PA plus one. The margin compares T2PA with the highest other AUROC on the same stratum.
- Figure 10 compares T2PA with NTS. The separate reverse-only comparison in the appendix uses the unrounded AUROCs in `results/transfer.csv` for the same four languages and three calibration tasks.
- Each HART source contributes a human and a generated draft and the two revisions. A win has weight 1 and a tie has weight 0.5. Every transition satisfies `before − lost + won = after`. For the complete T2PA score the 2,000 source pairs have no ties. The all-pairs AUROC decomposition in Table 17 uses a different unit.
- In Figure 8, Change is the matched AUROC minus the parent AUROC for T2PA. Gap is the matched AUROC of T2PA minus the best other score in the same stratum. Both differences are in percentage points.
- The matched RAID operation identifies which sources contribute to each row in both views. The no-operation row checks that neither AUROC nor within-source order changes. Each AUROC uses all positive–negative comparisons in its group. A change in same-source order concerns just one human and one generated text from that source.
- For the design folds, bin indices are `floor(8 C)` and `floor(8 D)` in nats. All occupied bins are present. The top strip sums observations at or above 5 nats on the D axis. The classification into credit regimes is computed from unbinned values.
- For threshold transfer, bin `k` contains score distances in `[k/100, (k+1)/100)` after applying the development direction and cutoff. The sum of counts for `k ≥ 0` reproduces the number flagged. The class sizes for each language are 500 at L3, 1,000 at L2 and 500 at L1. The displayed tail shares are evaluated on the fixed hundredth grid.

## Optional reconstruction with licensed inputs

Use the verified local resources and private working directories from Sections 2–8 of [REPRODUCIBILITY.md](../REPRODUCIBILITY.md). The normal CPU build does not run these commands. The panel and histogram reduction reuses saved scores, axes and fixed development cuts.

~~~bash
python graphics/paired_inputs.py --nts "$ASSETS/nts" --panel "$PANEL" \
  --cache "$WORK/traces" --dual "$WORK/dual" --extra "$WORK/paired_controls/all.csv" \
  --matched "$WORK/matched" --comparisons "$WORK/comparisons" \
  --output "$WORK/figure_groups"
~~~

For the optional development-only re-extraction, first review and verify the pinned local Falcon model code as required by the full replay. These commands require GPU inference and create new files. No parameters or thresholds are fit.

~~~bash
CUDA_VISIBLE_DEVICES="$GPU_ONE" python graphics/example.py \
  --nts "$ASSETS/nts" --model "$ASSETS/falcon" --allow-verified-falcon-code \
  --output "$WORK/recipe.json"
CUDA_VISIBLE_DEVICES="$GPU_ONE" python graphics/credits.py \
  --nts "$ASSETS/nts" --model "$ASSETS/falcon" --allow-verified-falcon-code \
  --cache "$WORK/traces" --output "$WORK/type_strata.csv" --joint "$WORK/type_joint.csv"
~~~

## Published reference values

These files use results from [Ma et al., ACL 2026](https://aclanthology.org/2026.acl-long.1748/). Measurements from the present study occupy separate blocks.

| File | Source tables | Scope |
| --- | --- | --- |
| `data/timing_reference.csv` | 3 | A40 seconds converted to ms, with memory in GB. The local RTX 3090 runs use MiB. |
| `data/supervised_reference.csv` | 4, 16, 17 | Domain AUROC comes from the detailed tables. Pooled values use the summary table. The last column preserves the separately reported RAID F1. |
| `data/published_languages.csv` | 11 | Sixty published AUROCs across four methods, three tasks and five languages. |
