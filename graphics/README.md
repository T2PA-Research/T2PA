# Rebuilding the T2PA figures and tables

Use a fresh copy of this package. Run the [integrity and CPU checks](../README.md#quick-check) from the archive root with Python 3.11 and the pinned requirements. For a single figure, run, for example, `python graphics/make_figures.py 2`. The drawing programs need the regular Times New Roman TrueType font. Set `T2PA_FONT` to its path if it is not installed under its family name. The archive contains no font files.

The PDF figures use the final ACL column width (218.27 bp) or text width (453.54 bp) with 10.4–10.6 bp regular labels. `inspect_figures.py` checks their physical dimensions, fonts, vector paths, text bounds and the 35 paired endpoints. The 10 pt tables use the unscaled ACL layout from the manuscript. `T2PA_OUT` sets the output root. The LaTeX source package supplies the table header colors and font command.

## Display inputs

| Figure | What is plotted | Inputs and scope |
| --- | --- | --- |
| 1 | Row-preserving exchange | A mathematical construction in `primary_figures.matrices`. Both matrices are tested against the scorer. |
| 2 | One complete detection | `data/recipe.json`, `example.py`, `results/cuts.csv` and the editable diagram in `art/`. The excerpt comes from development data. |
| 3 | Domain-level score margins | `simultaneous`, `historical_all`, `native_controls`, `lrr_bf16` and `data/panel_comparisons.csv`. Essays have no separate simultaneous interval. |
| 4 | Free and equal-count permutations | `followup/identity_ci`, `historical_all` and `new_aggregate`. The original mean weights the four tasks equally. |
| 5 | Draft revision | `data/edit_distributions.csv`, `origin_contrasts` and `pair_changes`. The first two panels use 2,000 texts per version. Panel c compares the two drafts of each source. Each block of panel d pools four million pairs. |
| 6 | Development cuts | `risk`, `human_risk` and `data/panel_policy.csv`. The 5% target applies to development FPR. The matched view inherits RAID calibration. |
| 7 | Type credit | `data/type_strata.csv` covers the 1,565 RAID design passages. Panel b pools type counts. Panel c averages within-passage contributions to A, including zeros for absent bins. |
| 8 | Operations and decoding | `data/panel_comparisons.csv`. All 12 configurations contribute to ranks, ranges and margins. Markers show six. |
| 9 | EvoBench | `transfer`. Each of the eight generator and domain cells contains 150 positives and 150 negatives. |
| 10 | HART news | `transfer` and `transfer_ci`. The horizontal axis measures recall and FPR. Paired intervals compare T2PA with NTS. |

Unqualified stems refer to CSV files under `results/`. The detector keys `rpa`, `r0` and `eq7` identify T2PA, the released NTS score and its joint-variance variant. `fast` uses two models and `fastsame` uses one. `registry.py` lists all twelve configurations. The independent source unit for the additional sample is a human/generated pair. The matched and parent views share these units. Ranks and margins compare unrounded measurements under the same protocol. Study-specific diagnostics and methods from published work appear in separate groups where needed.

## What the worked example retains

The first displayed token, *let*, is context. Rows 173–177 predict *it cool and store it*. The 5 × 4 matrix is a slice of the 186 × 101 observed-column matrix. Probability mass outside the four displayed columns is omitted. Two rows correspond to actual occurrences of *it*. The remaining 184 rows enter the column normalizer and entropy individually. In particular, `other_entropy` is their summed entropy contribution before grouping. Combining the displayed type with the other 100 types uses `other_numerator` and `other_weight`. The forward term uses the mean centered logit, the expected temperature difference and the mean conditional logit variance over all 186 rows. `example.replay` verifies the result against the stored full-passage score and reads the development cutoff.

The [draw.io source](art/fig2_assignment.drawio) has editable labels, grouped shapes and attached connectors. The [SVG](art/fig2_assignment.svg) is the print master. `pipeline.py` checks measured text, observed cells, bars, probability shading and decision markers before writing the vector PDF. The fixed artwork represents this one passage.

## Optional reconstruction with licensed inputs

Use the verified local resources and private working directories from Sections 2–8 of [REPRODUCIBILITY.md](../REPRODUCIBILITY.md). The normal CPU build does not run these commands. The panel and histogram reduction reuses saved scores, axes and fixed development cuts.

~~~bash
python graphics/paired_inputs.py --nts "$ASSETS/nts" --panel "$PANEL" \
  --cache "$WORK/traces" --extra "$WORK/paired_controls/all.csv" \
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
  --cache "$WORK/traces" --output "$WORK/type_strata.csv"
~~~

## Published reference values

These files use results from [Ma et al., ACL 2026](https://aclanthology.org/2026.acl-long.1748/). Measurements from the present study occupy separate blocks.

| File | Source tables | Scope |
| --- | --- | --- |
| `data/timing_reference.csv` | 3 | A40 seconds converted to ms, with memory in GB. The local RTX 3090 runs use MiB. |
| `data/supervised_reference.csv` | 4, 16, 17 | Domain AUROC comes from the detailed tables. Pooled values use the summary table. The last column preserves the separately reported RAID F1. |
| `data/published_languages.csv` | 11 | Sixty published AUROCs across four methods, three tasks and five languages. |
