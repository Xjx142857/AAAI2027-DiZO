# DiZO
DiZO is a zeroth-order optimization method for fine-tuning language models. It perturbs model parameters in both directions along several random vectors, groups examples by how much their loss differences vary across directions, and uses those groups to weight the gradient estimates. Gradient estimation uses only forward passes.

| Directory | Experiments | Data source |
| --- | --- | --- |
| [`medium_models/`](medium_models/) | Few-shot text classification with RoBERTa-large by default | Predefined local splits for SST-2, SST-5, RTE, SNLI, MNLI, and TREC |
| [`large_models/`](large_models/) | Classification and question answering with OPT-1.3B by default | Task datasets loaded through Hugging Face Datasets |

## Setup and usage

Both pipelines use Bash, Python, PyTorch, Transformers, `numpy`, `scikit-learn`, and `tqdm`. The large-model pipeline also needs `datasets` and `accelerate`. The medium-model pipeline also needs `jq`, `loralib`, `pandas`, and `filelock`. Make the pretrained model weights available before the first run. A CUDA-capable GPU is recommended.

From the repository root, run the large-model SST-2 experiment for 100 steps with evaluation every 50 steps.

```bash
cd large_models
TASK=SST2 MODEL=facebook/opt-1.3b STEPS=100 EVAL_STEPS=50 bash dizo.sh
```

The medium-model launcher is [`dizo.sh`](medium_models/dizo.sh). Use `TASK`, `K`, and `SEED` to select a local split. The default split is `medium_models/data/k-shot-1k-test/SST-2/16-42/`. Reproducing DiZO with this pipeline requires updating the entry point to select the `zo` training branch, aligning the zeroth-order arguments with the trainer, and resolving the `metrics.f1` import from [`large_models/metrics.py`](large_models/metrics.py).

## Outputs

- The large-model pipeline writes checkpoints and JSON evaluation metrics to `large_models/result/`.
- The medium-model pipeline writes validation and test metrics to `eval_results_<task>.txt` and `test_results_<task>.txt` under `medium_models/result/`.
