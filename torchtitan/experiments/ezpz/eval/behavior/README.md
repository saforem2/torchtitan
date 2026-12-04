# AGPT behavior evaluation

Run `behavior_eval.py` with the installed `lm-eval 0.4.12` runtime, a local Hugging Face checkpoint, and a new output path. The Sunspot launcher uses one visible XPU tile. Stage the pinned datasets and IFEval dependencies first. `--preflight` validates the task definitions, dataset revisions, splits, and panel indices.

```bash
python behavior_eval.py \
    --checkpoint /shared/agpt-2b-hf \
    --output /shared/results/agpt-2b-panel \
    --panel panel64.json --offline
```

Use the same panel, tokenizer configuration, and prompt mode for the base and both adapters. Pass `--adapter /shared/adapter.pt` to apply a campaign rank-16 adapter. `--limit 4` is a prefix smoke. Omit the panel and use `--limit 0` for full splits.

The five tasks are GSM8K, DROP, IFEval, HellaSwag, and ARC-Easy. The manifest records prompt mode, shots, decode caps, score precision, dataset revisions, task YAML hashes, and the panel hash. The result checker requires all expected document IDs for every scoring filter. Per-example records include generated responses on generation tasks. The 64-item panel supports paired diagnostics. Its ARC-Easy indices exclude six exact matches with the campaign SFT pool. Assess other overlaps separately as training sources change.
