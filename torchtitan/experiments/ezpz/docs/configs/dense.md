# Dense Models: AuroraGPT-{2,20}B

Multi-stage Pre-Training for AuroraGPT-{2, 20}B dense models using saforem2/torchtitan@ezpz.

- W\&B Report:
  [**Pre-Training AuroraGPT-20B with TorchTitan**](https://api.wandb.ai/links/aurora_gpt/ibv5q8u0)
- Training Scripts:
  - AuroraGPT-2B: [submit_agpt_2B.sh](../../submit/aurora/submit_agpt_2b.sh)
  - AuroraGPT-20B: [submit_agpt_20B.sh](../../submit/aurora/submit_agpt_20b.sh)
  - > **Note (2026-12-04):** the two scripts above are the legacy torch 2.10 v1
    > launchers. Production now runs every chain as a seat of
    > [`umbrella-20261130.pbs`](../../submit/aurora/umbrella-20261130.pbs)
    > (`LBS=2; GAS=1`, L138; per-seat GBS L150-155). See
    > [`production/README.md`](../production/README.md).

## Training Configs

- Model implementations:
  [torchtitan/experiments/ezpz/agpt/__init__.py](../../agpt/__init__.py)
- Training Configs:
  [torchtitan/experiments/ezpz/agpt/config_registry.py](../../agpt/config_registry.py)

|                       | AGPT-2B           | AGPT-20B          |
|-----------------------|-------------------|-------------------|
| **Architecture**      |                   |                   |
| Model dim             | 2048              | 5120              |
| Layers                | 12                | 64                |
| Heads                 | 16                | 40                |
| KV heads              | 4                 | 8                 |
| Hidden dim (FFN)      | 11008             | 14336 (1)         |
| Vocab size            | 256128            | 256128            |
| RoPE theta            | 50000             | 500000            |
| Attention backend     | sdpa              | sdpa              |
| **Training**          |                   |                   |
| Nodes                 | 256               | 256               |
| GPUs                  | 3072 (256×12)     | 3072 (256×12)     |
| Seq length            | 8192              | 8192              |
| Local batch size      | 2 (default)       | 2 (2)             |
| Global batch size     | 6144              | 6144              |
| Training steps        | 92,859            | 92,859            |
| Total tokens          | ~4.67T            | ~4.67T            |
| Activation checkpoint | selective (op) (3) | full              |
| **Optimizer**         |                   |                   |
| Type                  | SophiaG           | SophiaG           |
| Learning rate         | 2.28e-5           | 2.28e-5           |
| **Data**              |                   |                   |
| Dataset               | blendcorpus       | blendcorpus       |
| Data list             | olmo-mix-1124.txt | olmo-mix-1124.txt |
| **Checkpointing**     |                   |                   |
| Interval              | 100 steps         | 100 steps         |
| Keep latest k         | 0 (keep all)      | 0 (keep all)      |

Notes (added 2026-12-04, verified against HEAD `633d1af0c7`):

1. `agpt_configs["20B"]` sets `hidden_dim=compute_ffn_hidden_dim(5120,
   multiple_of=1024)` ([`agpt/__init__.py`](../../agpt/__init__.py) L873-881):
   `int(8*5120/3)=13653`, rounded up to a multiple of 1024 = **14336**. The
   earlier "~13312" was wrong.
2. Was "1". The 256N chain runs GBS 6144 = 256 x 12 x **2**
   ([`umbrella-20261130.pbs`](../../submit/aurora/umbrella-20261130.pbs) L138
   `LBS=2`, L152 `GBS_20B256=6144`). The 20B-512 lineage runs LBS 2 at GBS
   12288 (L150). `agpt()` itself defaults `local_batch_size=1`
   ([`agpt/config_registry.py`](../../agpt/config_registry.py) L249); the
   launcher overrides it.
3. HEAD `ezpz_agpt_2b` (what `agpt_2b` / `agpt_2b_real` build) uses
   `activation_checkpoint_mode="none"` (`config_registry.py` L492-493). The
   "selective (op)" entry is from the original 256N config and was not
   re-verified against that chain's logs.
