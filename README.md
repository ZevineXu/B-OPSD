# B-OPSD: On-Policy Self-Distillation with Self-Generated Problem Briefs


<p align="center">



---
## Overview

**B-OPSD** 



## Installation


```bash
conda env create -f environment.yml
conda activate opsd
```

```bash
pip install flash-attn==2.8.3 --no-build-isolation
```
If you encounter difficulties installing flash-attn, you can check the version matching your CUDA and PyTorch versions from the [flash-attention releases page](https://github.com/Dao-AILab/flash-attention/releases).

The code uses `trl`'s experimental GOLD trainer as a base.

## Repository Structure

```
├── b_opsd_trainer.py        # B-OPSDTrainer
├── b_opsd_train.py          # B-OPSD training entry point
├── opsd_trainer.py          # OPSDTrainer
├── data_collator.py         # Data collator for self-distillation
├── opsd_train.py            # OPSD training entry point
├── sft_train.py             # SFT baseline training entry point
├── grpo_train.py            # GRPO baseline training entry point
├── accelerate.yaml          # Accelerate config (multi-GPU)
├── scripts/
│   ├── run_opsd.sh          # Example launch script for B-OPSD
│   ├── run_opsd.sh          # Example launch script for OPSD
│   ├── run_sft.sh           # Example launch script for SFT
│   └── run_grpo.sh          # Example launch script for GRPO
└── eval/
    ├── evaluate_math.py     # Evaluation script (vLLM)
    └── run_eval.sh          # Example evaluation script
```

## Quick Start

### 1. Prepare the paths

Run all commands below from the repository root. Before launching training, update
`--model_name_or_path` in the selected script to point to your local Qwen3 model.

> [!IMPORTANT]
> When comparing or reproducing **B-OPSD and OPSD**, make sure both methods use
> exactly the same training data (the same dataset version, split, examples, and
> shuffle seed). In particular, check the `load_dataset(...)` calls in
> `b_opsd_train.py` and `opsd_train.py`. A result is not directly comparable if
> B-OPSD and OPSD were trained on different data.

### 2. Use the provided problem-brief cache

We provide pre-generated problem briefs in `contract_cache/`:

| Base model | Cache file |
| --- | --- |
| Qwen3-1.7B | `contract_cache/problem_briefs_my_v2_selfthink_1b_base_model.jsonl` |
| Qwen3-4B | `contract_cache/problem_briefs_my_v2_selfthink_4b_base_model.jsonl` |
| Qwen3-8B | `contract_cache/problem_briefs_my_v2_selfthink_8b_base_model.jsonl` |

Select the cache that matches the base model and add the following arguments to
the training command (the 1.7B cache is shown here):

```bash
--use_problem_brief \
--problem_brief_source base_model \
--problem_brief_cache_path ./contract_cache/problem_briefs_my_v2_selfthink_1b_base_model.jsonl
```

Cached briefs are reused when available; briefs missing from the cache are
generated and appended automatically. The cache records the source model path
and is validated when it is loaded. If your local path is different but points
to exactly the same model weights, allow the path-only mismatch with:

```bash
export PROBLEM_BRIEF_ALLOW_SOURCE_MODEL_MISMATCH=1
```

Do not enable this override when using different model weights.

### 3. Enable refresh mode

Refresh mode regenerates problem briefs with the current policy after each
intermediate saved checkpoint. Enable it by adding
`--refresh_problem_briefs_on_save`:

```bash
--use_problem_brief \
--problem_brief_source base_model \
--problem_brief_cache_path ./contract_cache/problem_briefs_my_v2_selfthink_1b_base_model.jsonl \
--refresh_problem_briefs_on_save \
--save_steps 25
```

The provided cache is used for the first training interval. After each
intermediate checkpoint is saved, the checkpoint policy generates the briefs
for the next interval. By default, refreshed caches are stored as
`<output_dir>/problem_brief_checkpoint_cache/checkpoint-<step>.jsonl`. To choose
another location, pass:

```bash
--problem_brief_refresh_cache_dir /path/to/refresh_cache
```

Refresh mode requires `--problem_brief_source base_model` and a positive
`--save_steps`. On a resumed run, an existing checkpoint-specific cache is
loaded and only missing briefs are generated.

### 4. Train and evaluate

The 1.7B example script already includes refresh mode. After checking its model,
dataset, output, and cache paths, launch it with:

```bash
bash scripts/run_b_opsd_1b.sh
```

To reproduce the OPSD baseline with the same model and training data:

```bash
bash scripts/run_opsd_1b.sh
```

Evaluate a trained checkpoint with:

```bash
cd eval
bash run_eval.sh
```



