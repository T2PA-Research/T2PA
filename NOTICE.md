# Third-party material and terms

Figure 2 quotes the six-token fragment “let it cool and store it” from a generated recipe in the public RAID development data distributed with the NTS benchmark. The example includes a small slice of the predicted probabilities and sufficient statistics for the worked calculation. The reference CSVs in `graphics/data/` transcribe numerical results reported by Ma et al. (ACL 2026). The [display guide](graphics/README.md) identifies the tables. Full datasets, passage identifiers, checkpoints and third-party source trees are excluded.

Where a baseline exists in a public release, the scripts import it from your local copy or reimplement its formula. They read the following resources from local copies that you obtain yourself, under their own terms. Exact revisions and file digests are in `protocols/assets.json`.

- NTS code and benchmark files, Ma et al., ACL 2026. The pinned revision has no license file.
- RAID, Dugan et al., ACL 2024.
- HART, Bao et al., 2025, and EvoBench, Yu et al., 2025.
- Human essay cohorts, Liang et al., Patterns 2023.
- Falcon-7B, Falcon-7B-Instruct and Qwen2.5-0.5B snapshots.

`code/likelihood.py` reconstructs a helper that the NTS release calls and does not include. It follows the public Fast-DetectGPT implementation of DetectLLM (Su et al., 2023).

No license has been chosen for the code in this package. Until the authors add one, the usual copyright terms apply.
