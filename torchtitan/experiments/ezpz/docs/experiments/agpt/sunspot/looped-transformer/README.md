# Sunspot AGPT dense vs. looped pilot

**Status, December 1, 2026.** Sunspot is the selected target. No jobs have been
submitted. The Cloud workspace has no PBS client or configured Sunspot SSH
identity. A direct SSH check stopped at hostname resolution. The figures below
contain config calculations and historical dense measurements. The pilot has
no measured throughput, memory, loss, or perplexity yet.

## Comparison matrix

Each looped preset instantiates the first half of the matching dense decoder and
applies it twice. Both arms use one embedding table, final norm, and LM head.
This matches block applications and estimated training FLOPs per token within a
pair. Weight sharing reduces unique parameters and leaves the number of
activation-producing block applications unchanged.

| Size | Dense selector | Looped selector | Dense blocks | Looped blocks × passes | Parameter reduction |
|---|---|---|---:|---:|---:|
| 2B | `agpt-2b` | `agpt-2b-looped` | 12 | 6 × 2 | 23.6% |
| 4B | `agpt-4b` | `agpt-4b-looped` | 40 | 20 × 2 | 43.5% |
| 10B | `agpt-10b` | `agpt-10b-looped` | 48 | 24 × 2 | 45.7% |
| 20B | `agpt-20b` | `agpt-20b-looped` | 64 | 32 × 2 | 43.7% |

![Grouped bars showing unique trainable parameter counts for the four model pairs](figures/parameter-counts.png)

The 2B and 20B presets use Gemma assets and BlendCorpus. The 4B and 10B presets
use the 4K OLMo recipes with DP12-compatible FFN widths and load raw training
shards through `AGPT_V2_DATA_MANIFEST`. Keep the tokenizer and training data
order identical within each pair. The looped models use native TorchTitan
checkpoints and pipeline parallel degree 1.

## Historical reference and capacity

![Historical Sunspot tokens per second per XPU for dense 2B and 20B by node count](figures/historical-sunspot-throughput.png)

The April 2026 Sunspot dense runs used PyTorch 2.10, FSDP, compile, full
activation checkpointing, and one sequence per device per microbatch. The 2B
series used 4K context and the 20B series used 8K. At 8 nodes, the recorded
aggregate rates imply approximately **5.4 hours for dense 2B** and **79 hours
for dense 20B** at 10B tokens each, before validation, checkpointing, and
restarts. These are historical capacity estimates under those settings.
Use the matched pilot throughput to budget each arm and size any PBS restart
segments. [Sunspot 2B table](../../../../scaling/agpt-2b.md#sunspot-weak-scaling-torch-210-164-nodes-april-2026) · [Sunspot 20B table](../../../../scaling/agpt-20b.md#sunspot-weak-scaling-torch-210-164-nodes)

![Historical Aurora dense 4B training cross-entropy versus tokens, with a marker at the proposed 10B budget](figures/historical-aurora-training-loss.png)

The Aurora 4B trace shows the early training regime that a 10B-token pilot
would sample. It uses a different allocation and schedule and records training
cross-entropy. The Sunspot quality comparison uses held-out cross-entropy and
perplexity. [Aurora 4B production trace, job 9053470](../../../../production/agpt/4b/README.md)

## Run protocol

1. On Sunspot, use a pinned checkout under the project filesystem, with logs,
   caches, and checkpoints on `/lus/tegu`. Complete the ALCF job preflight
   before submission. Verify the dataset and asset paths, runtime versions,
   and source SHA. Record the exact resolved config and PBS job ID for each arm.
2. Start with 50 optimizer steps per arm on the same allocation and mesh within
   each pair. Match effective token batch, context, precision, optimizer, LR,
   compile, rematerialization, seed, and checkpoint cadence. Use separate
   output directories. Compare median and spread over steps 11–50 for
   tokens/sec and step time. Capture effective TFLOP/s, MFU, data-loading time,
   and peak active memory. Preserve startup and compile time to account for
   the full job cost.
3. Start the quality runs from fresh weights. Use 10B tokens **per arm**
   (80B across eight arms). Calculate the step cap from the global token batch
   with `ceil(10_000_000_000 / tokens_per_train_step)`. Record the actual
   cumulative token count and use a matched LR schedule within each pair.
   Confirm both arms can save and resume native checkpoints before the full
   budget. A 100B-token extension would total 800B training tokens.
4. Evaluate both arms on the same held-out documents with the same tokenizer
   and evaluation token budget. For 4B and 10B, use a held-out Grain loader
   with the OLMo tokenizer. For 2B and 20B, use the held-out Gemma BlendCorpus
   split. Target evaluation at 0.1B, 0.5B, 1B, 2B, 5B and 10B training tokens
   using the nearest matched optimizer steps. Report token-weighted validation
   cross-entropy and perplexity computed as its exponential. Compare
   perplexity only within pairs.

## Results to capture

Archive raw step metrics and stdout beside the resolved configs, training and
validation manifest identities, software versions, scheduler logs, and
checkpoint IDs. Report median and spread by arm for throughput, time/update,
TFLOP/s and MFU. Include peak active memory by arm. Plot held-out loss and
perplexity versus training tokens and cumulative wall time. Record optimizer
steps, actual token counts, and accelerator-hours at each milestone so any
throughput/quality trade-off can be checked against the underlying runs.

Regenerate the checked-in figures with `python plot.py` using Matplotlib.
