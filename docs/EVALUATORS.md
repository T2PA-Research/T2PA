# Frozen evaluators

This study trains no detector or adapter weights. The configuration in `protocols/comparison.json` and the calibration values in `results/cuts.csv` specify the scoring and decision rules. The aggregate artifact contains no third-party checkpoints. The authorized model snapshots live separately from the project.

| Use | Base snapshot |
| --- | --- |
| Primary English experiment, cross-language and sample and transfer checks | [Falcon-7B](https://huggingface.co/tiiuae/falcon-7b/tree/ec89142b67d748a1865ea4451372db8313ada0d8) |
| Two-model controls, paired with the Falcon base | [Falcon-7B-Instruct](https://huggingface.co/tiiuae/falcon-7b-instruct/tree/8782b5c5d8c9290412416618f36a133653e85285) |
| Small-model follow-up | [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) |

Use `code/check_assets.py` to compare the weight files and the tokenizer, configuration and model implementation to the pinned source digests. A missing or mismatched file stops this check. Study the imported model and evaluation code before execution. The main experiment uses the exact locally reviewed Falcon implementation from the pinned model revision. Native and legacy implementations need not give identical scores.
