# MyZO

MyZO is a lightweight training framework for large language models based on zeroth-order optimization. It is designed for efficient fine-tuning and evaluation on standard NLP tasks, with emphasis on memory efficiency and reproducible experiments.

## Overview

This repository supports:

- standard supervised fine-tuning;
- zeroth-order optimization (MeZO);
- an enhanced variant with hard/easy direction scoring (DiZO);
- evaluation on multiple classification and generation-style tasks.

The implementation is built around a single training entry point in run.py and is driven by shell scripts for practical experiment launching.

## Key files

- run.py: main training and evaluation pipeline.
- mezo.sh: launch script for MeZO and DiZO experiments.
- finetune.sh: launch script for regular fine-tuning.
- tasks.py, trainer.py, utils.py: task definitions, training logic, and helper functions.

## Quick start

A typical experiment can be launched as follows:

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL=facebook/opt-1.3b \
TASK=SST2 \
MODE=ft \
LR=1e-7 \
EPS=1e-3 \
STEPS=20000 \
bash dizo.sh
```

The script will train the selected model, save checkpoints and evaluation results under the result directory, and log the run configuration for reproducibility.

## Requirements
python 3.10.20
- Python 3.10 
- torch 2.13.0
- Transformers  5.14.1
- Datasets
- A CUDA-enabled GPU is recommended for large models

## Notes

This repository is intended for research and experimental use. Users may adjust hyperparameters such as learning rate, batch size, optimization steps, and task-specific settings according to their hardware and objectives.