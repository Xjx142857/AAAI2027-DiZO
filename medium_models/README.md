# Medium Models

This directory contains the medium-scale experimental pipeline for few-shot text classification. The code is built on top of Hugging Face Transformers and is designed for prompt-based tuning, standard fine-tuning, and lightweight linear-head training under controlled k-shot splits.

## Scope

The project targets sentence classification and natural language inference benchmarks, including SST-2, SST-5, RTE, SNLI, MNLI, and TREC. Each experiment reads a predefined k-shot split from the local data folder, applies a task-specific prompt template and label-word mapping, and reports validation and test performance in the result directory.

## Main Components

- run.py: experiment entry point and argument parser.
- run_fewshot.sh: main launcher for few-shot runs with task-specific templates.
- finetune.sh: convenience wrapper for prompt-style fine-tuning sweeps.
- src/: dataset processing, model definitions, custom trainers, and evaluation logic.
- data/k-shot-1k-test/: prepared few-shot splits grouped by task, shot size, and seed.
- result/: saved checkpoints, logs, and prediction outputs.

## Requirements

The codebase assumes a Python environment with PyTorch, Transformers, NumPy, scikit-learn, pandas, tqdm, filelock, and optional distributed-training dependencies. A Linux-style shell environment is also assumed for the provided bash scripts.

## Data Layout

Few-shot data are organized as:

```text
data/k-shot-1k-test/<TASK>/<K>-<SEED>/
```

For example, the split for 16-shot SST-2 with seed 42 is stored under:

```text
data/k-shot-1k-test/SST-2/16-42/
```

## Quick Start
Make sure you have create a result fold.
Run a default prompt-based experiment:

```bash
bash dizo.sh
```

Run a specific task, model, and shot setting:

```bash
TASK=RTE K=16 SEED=42 MODEL=roberta-large bash dizo.sh
```

Run the fine-tuning wrapper with explicit optimization settings:

```bash
TASK=SST-2 K=16 SEED=42 BS=8 LR=1e-5 STEP=1000 bash finetune.sh
```

## Key Arguments

- TASK: benchmark name.
- K: number of training examples per split.
- SEED: data split seed and training seed.
- MODEL: pretrained backbone, such as roberta-large.
- TYPE: learning mode, typically prompt or finetune.
- TRAINER: trainer variant, such as standard or linearhead.
- STEPS: maximum optimization steps.

## Outputs

Experimental artifacts are written to:

```text
result/<TASK>-<MODEL>-<TYPE>-<TRAINER>-<TAG>/<K>-<SEED>/
```

This folder typically contains checkpoints, trainer states, evaluation logs, and prediction files. Auxiliary scripts in tools/ can be used to prepare splits or aggregate results after multiple runs.

## Notes

This implementation is intended for reproducible few-shot benchmarking rather than general-purpose training at scale. To ensure comparability across runs, keep the predefined data splits, prompt templates, and random seeds fixed unless the experimental protocol explicitly requires otherwise.
