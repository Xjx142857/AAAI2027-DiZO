import contextlib
import functools
import glob
import inspect
import math
import os
import random
import re
import shutil
import sys
import time
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union
import copy
from metrics import f1
from tqdm.auto import tqdm
from transformers import Trainer
from sklearn.linear_model import LinearRegression, LogisticRegression, LogisticRegressionCV
try:
    from transformers.hyperparameter_search import default_hp_search_backend
except Exception:
    default_hp_search_backend = None
import importlib.util
def is_fairscale_available():
    return importlib.util.find_spec("fairscale") is not None
import numpy as np
import torch
import torch.distributed as dist
from packaging import version
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
import torch.nn.functional as F
try:
    from huggingface_hub import Repository
except Exception:
    Repository = None

from transformers import __version__
from transformers.configuration_utils import PretrainedConfig
from transformers.data.data_collator import DataCollator, DataCollatorWithPadding, default_data_collator
from transformers.debug_utils import DebugOption, DebugUnderflowOverflow

# ---- Compatibility layer for modern Transformers / Python 3.10+ ----
try:
    from transformers.integrations.deepspeed import deepspeed_init, is_deepspeed_zero3_enabled
except Exception:
    try:
        from transformers.deepspeed import deepspeed_init, is_deepspeed_zero3_enabled
    except Exception:
        def deepspeed_init(*args, **kwargs):
            raise RuntimeError("DeepSpeed is not available in this Transformers installation.")
        def is_deepspeed_zero3_enabled():
            return False

try:
    from transformers.dependency_versions_check import dep_version_check
except Exception:
    def dep_version_check(*args, **kwargs):
        return None

try:
    from transformers.modelcard import TrainingSummary
except Exception:
    TrainingSummary = None

try:
    from transformers.modeling_utils import PreTrainedModel, load_sharded_checkpoint, unwrap_model
except Exception:
    from transformers.modeling_utils import PreTrainedModel, unwrap_model
    load_sharded_checkpoint = None

try:
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES, MODEL_MAPPING_NAMES
except Exception:
    MODEL_FOR_CAUSAL_LM_MAPPING_NAMES = {}
    MODEL_MAPPING_NAMES = {}

from transformers.optimization import Adafactor, get_scheduler

try:
    from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
except Exception:
    ALL_LAYERNORM_LAYERS = []

_torch_base_version = version.parse(version.parse(torch.__version__).base_version)
is_torch_greater_or_equal_than_1_10 = _torch_base_version >= version.parse("1.10")
is_torch_less_than_1_11 = _torch_base_version < version.parse("1.11")

from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer_callback import (
    CallbackHandler,
    DefaultFlowCallback,
    PrinterCallback,
    ProgressCallback,
    TrainerCallback,
    TrainerControl,
    TrainerState,
)
try:
    from transformers.trainer_callback import ExportableState
except Exception:
    class ExportableState:
        pass

import transformers.trainer_pt_utils as _trainer_pt_utils
DistributedLengthGroupedSampler = getattr(_trainer_pt_utils, "DistributedLengthGroupedSampler", None)
DistributedSamplerWithLoop = getattr(_trainer_pt_utils, "DistributedSamplerWithLoop", None)
DistributedTensorGatherer = getattr(_trainer_pt_utils, "DistributedTensorGatherer", None)
IterableDatasetShard = getattr(_trainer_pt_utils, "IterableDatasetShard", tuple())
LabelSmoother = getattr(_trainer_pt_utils, "LabelSmoother", None)
LengthGroupedSampler = getattr(_trainer_pt_utils, "LengthGroupedSampler", None)
SequentialDistributedSampler = getattr(_trainer_pt_utils, "SequentialDistributedSampler", None)
ShardSampler = getattr(_trainer_pt_utils, "ShardSampler", None)
distributed_broadcast_scalars = getattr(_trainer_pt_utils, "distributed_broadcast_scalars", None)
distributed_concat = getattr(_trainer_pt_utils, "distributed_concat", None)
find_batch_size = getattr(_trainer_pt_utils, "find_batch_size", None)
get_module_class_from_name = getattr(_trainer_pt_utils, "get_module_class_from_name", None)
get_parameter_names = getattr(_trainer_pt_utils, "get_parameter_names", None)
nested_concat = getattr(_trainer_pt_utils, "nested_concat", None)
nested_detach = getattr(_trainer_pt_utils, "nested_detach", None)
nested_numpify = getattr(_trainer_pt_utils, "nested_numpify", None)
nested_truncate = getattr(_trainer_pt_utils, "nested_truncate", None)
nested_xla_mesh_reduce = getattr(_trainer_pt_utils, "nested_xla_mesh_reduce", lambda x, *args, **kwargs: x)
reissue_pt_warnings = getattr(_trainer_pt_utils, "reissue_pt_warnings", lambda *args, **kwargs: None)

import transformers.trainer_utils as _trainer_utils
PREFIX_CHECKPOINT_DIR = getattr(_trainer_utils, "PREFIX_CHECKPOINT_DIR", "checkpoint")
BestRun = getattr(_trainer_utils, "BestRun", None)
EvalLoopOutput = getattr(_trainer_utils, "EvalLoopOutput", None)
EvalPrediction = getattr(_trainer_utils, "EvalPrediction", None)
FSDPOption = getattr(_trainer_utils, "FSDPOption", None)
HPSearchBackend = getattr(_trainer_utils, "HPSearchBackend", None)
HubStrategy = getattr(_trainer_utils, "HubStrategy", None)
IntervalStrategy = getattr(_trainer_utils, "IntervalStrategy", None)
PredictionOutput = getattr(_trainer_utils, "PredictionOutput", None)
RemoveColumnsCollator = getattr(_trainer_utils, "RemoveColumnsCollator", None)
TrainerMemoryTracker = getattr(_trainer_utils, "TrainerMemoryTracker", None)
TrainOutput = getattr(_trainer_utils, "TrainOutput")
default_compute_objective = getattr(_trainer_utils, "default_compute_objective", None)
denumpify_detensorize = getattr(_trainer_utils, "denumpify_detensorize", lambda x: x)
enable_full_determinism = getattr(_trainer_utils, "enable_full_determinism", None)
find_executable_batch_size = getattr(_trainer_utils, "find_executable_batch_size", None)
get_last_checkpoint = getattr(_trainer_utils, "get_last_checkpoint", None)
has_length = getattr(_trainer_utils, "has_length", lambda x: hasattr(x, "__len__"))
number_of_arguments = getattr(_trainer_utils, "number_of_arguments", None)
seed_worker = getattr(_trainer_utils, "seed_worker", None)
set_seed = getattr(_trainer_utils, "set_seed", None)
speed_metrics = getattr(_trainer_utils, "speed_metrics")

try:
    from transformers.trainer import hp_params
except Exception:
    def hp_params(assignments):
        return assignments if isinstance(assignments, dict) else {}

from transformers.training_args import OptimizerNames, ParallelMode, TrainingArguments

import transformers.utils as _tf_utils
CONFIG_NAME = getattr(_tf_utils, "CONFIG_NAME", "config.json")
WEIGHTS_INDEX_NAME = getattr(_tf_utils, "WEIGHTS_INDEX_NAME", "pytorch_model.bin.index.json")
WEIGHTS_NAME = getattr(_tf_utils, "WEIGHTS_NAME", "pytorch_model.bin")
find_labels = getattr(_tf_utils, "find_labels", None)
get_full_repo_name = getattr(_tf_utils, "get_full_repo_name", None)
is_apex_available = getattr(_tf_utils, "is_apex_available", lambda: False)
is_datasets_available = getattr(_tf_utils, "is_datasets_available", lambda: False)
is_in_notebook = getattr(_tf_utils, "is_in_notebook", lambda: False)
is_ipex_available = getattr(_tf_utils, "is_ipex_available", lambda: False)
is_sagemaker_dp_enabled = getattr(_tf_utils, "is_sagemaker_dp_enabled", lambda: False)
is_sagemaker_mp_enabled = getattr(_tf_utils, "is_sagemaker_mp_enabled", lambda: False)
is_torch_tensorrt_fx_available = getattr(_tf_utils, "is_torch_tensorrt_fx_available", lambda: False)
is_torchdynamo_available = getattr(_tf_utils, "is_torchdynamo_available", lambda: False)
logging = getattr(_tf_utils, "logging")

if hasattr(_tf_utils, "is_torch_tpu_available"):
    is_torch_tpu_available = _tf_utils.is_torch_tpu_available
else:
    _is_torch_xla_available = getattr(_tf_utils, "is_torch_xla_available", lambda *args, **kwargs: False)
    def is_torch_tpu_available(*args, **kwargs):
        try:
            return bool(_is_torch_xla_available())
        except TypeError:
            return bool(_is_torch_xla_available)

try:
    from transformers.utils.generic import ContextManagers
except Exception:
    ContextManagers = contextlib.ExitStack


_is_native_cpu_amp_available = is_torch_greater_or_equal_than_1_10

DEFAULT_CALLBACKS = [DefaultFlowCallback]
DEFAULT_PROGRESS_CALLBACK = ProgressCallback

if is_in_notebook():
    from .utils import NotebookProgressCallback

    DEFAULT_PROGRESS_CALLBACK = NotebookProgressCallback

if is_apex_available():
    from apex import amp

if is_datasets_available():
    import datasets

FullyShardedDDP = ShardedDDP = auto_wrap = OSS = ShardedGradScaler = None
if is_fairscale_available():
    try:
        dep_version_check("fairscale")
        import fairscale
        from fairscale.nn.data_parallel import FullyShardedDataParallel as FullyShardedDDP
        from fairscale.nn.data_parallel import ShardedDataParallel as ShardedDDP
        from fairscale.nn.wrap import auto_wrap
        from fairscale.optim import OSS
        from fairscale.optim.grad_scaler import ShardedGradScaler
    except Exception as e:
        logger = logging.get_logger(__name__)
        logger.warning(f"fairscale is installed but could not be imported safely: {e}")


if is_sagemaker_mp_enabled():
    import smdistributed.modelparallel.torch as smp
    from smdistributed.modelparallel import __version__ as SMP_VERSION

    IS_SAGEMAKER_MP_POST_1_10 = version.parse(SMP_VERSION) >= version.parse("1.10")

    from .trainer_pt_utils import smp_forward_backward, smp_forward_only, smp_gather, smp_nested_concat
else:
    smp = None
    IS_SAGEMAKER_MP_POST_1_10 = False


if TYPE_CHECKING:
    import optuna

logger = logging.get_logger(__name__)


def _arg_get(args, name, default=None):
    """Read TrainingArguments fields safely across Transformers versions."""
    return getattr(args, name, default)


def _arg_bool(args, name, default=False):
    return bool(getattr(args, name, default))


def _arg_device(args):
    device = getattr(args, "device", None)
    if device is not None:
        return device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _arg_world_size(args):
    return int(getattr(args, "world_size", 1) or 1)


def _arg_grad_accum(args):
    return int(getattr(args, "gradient_accumulation_steps", 1) or 1)


def _arg_train_batch_size(args):
    if hasattr(args, "train_batch_size"):
        return int(getattr(args, "train_batch_size"))
    return int(getattr(args, "per_device_train_batch_size", 1))


def _arg_past_index(args):
    return int(getattr(args, "past_index", -1))


def _arg_should_save(args):
    return bool(getattr(args, "should_save", True))


TRAINING_ARGS_NAME = "training_args.bin"
TRAINER_STATE_NAME = "trainer_state.json"
OPTIMIZER_NAME = "optimizer.pt"
SCHEDULER_NAME = "scheduler.pt"
SCALER_NAME = "scaler.pt"


class OurTrainer(Trainer):

    def _get_learning_rate(self):
        if hasattr(Trainer, "_get_learning_rate"):
            return Trainer._get_learning_rate(self)
        if getattr(self, "lr_scheduler", None) is not None and hasattr(self.lr_scheduler, "get_last_lr"):
            lrs = self.lr_scheduler.get_last_lr()
            if len(lrs) > 0:
                return lrs[0]
        return getattr(self.args, "learning_rate", None)


    def _safe_nested_gather(self, tensors):
        if hasattr(super(), "_nested_gather"):
            try:
                return super()._nested_gather(tensors)
            except Exception:
                pass

        if not torch.is_tensor(tensors):
            tensors = torch.tensor(tensors, device=_arg_device(self.args), dtype=torch.float32)

        if dist.is_available() and dist.is_initialized():
            tensor = tensors.detach()
            if tensor.dim() == 0:
                tensor = tensor.reshape(1)
            gathered = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, tensor)
            return torch.cat(gathered, dim=0)

        return tensors.detach()

    def _safe_loss_scalar(self, tr_loss):
        gathered = self._safe_nested_gather(tr_loss)
        if torch.is_tensor(gathered):
            return gathered.float().mean().item()
        return float(gathered)

    def _ensure_stateful_callbacks(self):
        if not hasattr(self, "control") or self.control is None:
            self.control = TrainerControl()

        if not isinstance(getattr(self.state, "stateful_callbacks", None), dict):
            self.state.stateful_callbacks = {}

        exportable_callbacks = [
            cb for cb in self.callback_handler.callbacks + [self.control]
            if isinstance(cb, ExportableState)
        ]

        name_count = {}
        for cb in exportable_callbacks:
            name = cb.__class__.__name__
            name_count[name] = name_count.get(name, 0) + 1

        for cb in exportable_callbacks:
            name = cb.__class__.__name__
            if name not in self.state.stateful_callbacks:
                if name_count[name] > 1:
                    self.state.stateful_callbacks[name] = []
                else:
                    self.state.stateful_callbacks[name] = cb.state()


    def _inner_training_loop(
        self, batch_size=None, args=None, resume_from_checkpoint=None, trial=None, ignore_keys_for_eval=None
    ):
        """
        We overload the original training loop to add linear probing and MeZO. Search key word "MeZO added"
        for those updates.
        """
        self._train_batch_size = batch_size
        train_dataloader = self.get_train_dataloader()

        if self.args.linear_probing:

            def _get_token_prediction_layer(model):
                if model.config.model_type == "opt":
                    return model.lm_head
                else:
                    raise NotImplementedError(model.config.model_type)

            def _extract_features(model, *args, **kwargs):
                """some magic for getting features pre last layer"""
                features = {}
                def __hook(model_, input_, output_):
                    features["features"] = input_[0].detach()

                _get_token_prediction_layer(model).register_forward_hook(__hook)
                model.forward(*args, **kwargs)
                return features["features"]

            logger.info("Linear probing")
            logger.info("Starting to get features for training dataset")
            targets = []
            features = []
            with torch.inference_mode():
                for step, inputs in enumerate(tqdm(train_dataloader)):
                    for k, v in inputs.items():
                        if isinstance(v, torch.Tensor):
                            inputs[k] = v.to(getattr(self.model, "device", torch.device("cuda:0" if torch.cuda.is_available() else "cpu")))
                        
                    feature = _extract_features(self.model, **self._strip_meta_from_inputs(inputs))
                    target = inputs["labels"]

                    assert not self.args.train_as_classification and self.args.only_train_option
                    feature, target = feature[:, :-1], target[:, 1:]
                    for _i, _len in enumerate(inputs["option_len"]):
                        features.append(feature[_i, -_len:])
                        targets.append(target[_i, -_len:])

            logger.info("Finished getting features for training dataset")

            features = torch.cat(features, dim=0).cpu().numpy()
            targets = torch.cat(targets, dim=0).cpu().numpy()
            if self.model.config.model_type in ["opt", "gpt2"]:
                use_bias = False
            else:
                raise NotImplementedError
            tol = 0.01 if self.args.lp_early_stopping else 1e-4
            max_iter = 1000 if self.args.lp_early_stopping else 5000

            logger.info("Fitting logistic regression...")
            reg = LogisticRegressionCV(max_iter=max_iter, fit_intercept=use_bias, multi_class="multinomial", random_state=0, tol=tol, n_jobs=-1).fit(features, targets)
            logger.info("Done")

            logger.info("Assigning weights to model")
            decoder = _get_token_prediction_layer(self.model)
            coef_torch = torch.tensor(reg.coef_, device=decoder.weight.device, dtype=decoder.weight.dtype)
            if use_bias:
                bias_torch = torch.tensor(reg.intercept_, device=decoder.weight.device, dtype=decoder.weight.dtype)
            if coef_torch.shape[0] == 1: 
                assert len(reg.classes_) == 2
                coef_torch = torch.cat([-coef_torch / 2, coef_torch / 2], dim=0)
                if use_bias:
                    bias_torch = torch.cat([-bias_torch / 2, bias_torch / 2], dim=0)

            for _i, token_id in enumerate(reg.classes_):
                decoder.weight.data[token_id] = coef_torch[_i]
                if use_bias:
                    decoder.bias.data[token_id] = bias_torch[_i]

            return None
        total_train_batch_size = _arg_train_batch_size(args) * _arg_grad_accum(args) * _arg_world_size(args)

        len_dataloader = None
        if has_length(train_dataloader):
            len_dataloader = len(train_dataloader)
            num_update_steps_per_epoch = len_dataloader // _arg_grad_accum(args)
            num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
            num_examples = self.num_examples(train_dataloader)
            if args.max_steps > 0:
                max_steps = args.max_steps
                num_train_epochs = args.max_steps // num_update_steps_per_epoch + int(
                    args.max_steps % num_update_steps_per_epoch > 0
                )
                num_train_samples = args.max_steps * total_train_batch_size
            else:
                max_steps = math.ceil(args.num_train_epochs * num_update_steps_per_epoch)
                num_train_epochs = math.ceil(args.num_train_epochs)
                num_train_samples = self.num_examples(train_dataloader) * args.num_train_epochs
        elif args.max_steps > 0: 
            max_steps = args.max_steps
            num_train_epochs = sys.maxsize
            num_update_steps_per_epoch = max_steps
            num_examples = total_train_batch_size * args.max_steps
            num_train_samples = args.max_steps * total_train_batch_size
        else:
            raise ValueError(
                "args.max_steps must be set to a positive value if dataloader does not have a length, was"
                f" {args.max_steps}"
            )

        if DebugOption.UNDERFLOW_OVERFLOW in self.args.debug:
            if getattr(self.args, "n_gpu", 1) > 1:
                raise ValueError(
                    "Currently --debug underflow_overflow is not supported under DP. Please use DDP"
                    " (torch.distributed.launch)."
                )
            else:
                debug_overflow = DebugUnderflowOverflow(self.model)  # noqa

        delay_optimizer_creation = (
            is_sagemaker_mp_enabled()
            or getattr(self, "is_fsdp_enabled", False)
            or getattr(self, "is_fsdp_xla_enabled", False)
        )

        if args.deepspeed:
            self.optimizer, self.lr_scheduler = deepspeed_init(
                self, num_training_steps=max_steps, resume_from_checkpoint=resume_from_checkpoint
            )
        elif not delay_optimizer_creation:
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)


        if not hasattr(self, "control") or self.control is None:
            self.control = TrainerControl()

        exportable_callbacks = [
            cb for cb in self.callback_handler.callbacks + [self.control]
            if isinstance(cb, ExportableState)
        ]
        try:
            self.state = TrainerState(
                is_local_process_zero=self.is_local_process_zero(),
                is_world_process_zero=self.is_world_process_zero(),
                stateful_callbacks=exportable_callbacks,
            )
        except TypeError:
            self.state = TrainerState(
                is_local_process_zero=self.is_local_process_zero(),
                is_world_process_zero=self.is_world_process_zero(),
            )
            self.state.stateful_callbacks = {}
        self.state.is_hyper_param_search = trial is not None

        if args.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        model = self._wrap_model(self.model_wrapped)

        if is_sagemaker_mp_enabled() and resume_from_checkpoint is not None:
            self._load_from_checkpoint(resume_from_checkpoint, model)

        if model is not self.model:
            self.model_wrapped = model

        if delay_optimizer_creation:
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)
        self._load_optimizer_and_scheduler(resume_from_checkpoint)

        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {num_examples}")
        logger.info(f"  Num Epochs = {num_train_epochs}")
        logger.info(f"  Instantaneous batch size per device = {getattr(args, 'per_device_train_batch_size', _arg_train_batch_size(args))}")
        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size}")
        logger.info(f"  Gradient Accumulation steps = {_arg_grad_accum(args)}")
        logger.info(f"  Total optimization steps = {max_steps}")
        logger.info(
            f"  Number of trainable parameters = {sum(p.numel() for p in model.parameters() if p.requires_grad)}"
        )

        self.state.epoch = 0
        start_time = time.time()
        epochs_trained = 0
        steps_trained_in_current_epoch = 0
        steps_trained_progress_bar = None

        if resume_from_checkpoint is not None and os.path.isfile(
            os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME)
        ):
            self.state = TrainerState.load_from_json(os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME))
            if hasattr(self, "_load_callback_state"):
                self._load_callback_state()
            self._ensure_stateful_callbacks()
            epochs_trained = self.state.global_step // num_update_steps_per_epoch
            if not args.ignore_data_skip:
                steps_trained_in_current_epoch = self.state.global_step % (num_update_steps_per_epoch)
                steps_trained_in_current_epoch *= _arg_grad_accum(args)
            else:
                steps_trained_in_current_epoch = 0

            logger.info("  Continuing training from checkpoint, will skip to saved global_step")
            logger.info(f"  Continuing training from epoch {epochs_trained}")
            logger.info(f"  Continuing training from global step {self.state.global_step}")
            if not args.ignore_data_skip:
                logger.info(
                    f"  Will skip the first {epochs_trained} epochs then the first {steps_trained_in_current_epoch} "
                    "batches in the first epoch. If this takes a lot of time, you can add the `--ignore_data_skip` "
                    "flag to your launch command, but you will resume the training on data already seen by your model."
                )
                if self.is_local_process_zero() and not args.disable_tqdm:
                    steps_trained_progress_bar = tqdm(total=steps_trained_in_current_epoch)
                    steps_trained_progress_bar.set_description("Skipping the first batches")

        self.callback_handler.model = self.model
        self.callback_handler.optimizer = self.optimizer
        self.callback_handler.lr_scheduler = self.lr_scheduler
        self.callback_handler.train_dataloader = train_dataloader
        if self.hp_name is not None and self._trial is not None:  
            self.state.trial_name = self.hp_name(self._trial)
        if trial is not None:
            assignments = trial.assignments if self.hp_search_backend == HPSearchBackend.SIGOPT else trial
            self.state.trial_params = hp_params(assignments)
        else:
            self.state.trial_params = None
        self.state.max_steps = max_steps
        self.state.num_train_epochs = num_train_epochs
        self.state.is_local_process_zero = self.is_local_process_zero()
        self.state.is_world_process_zero = self.is_world_process_zero()

        tr_loss = torch.tensor(0.0).to(_arg_device(args))
        self._total_loss_scalar = 0.0
        self._globalstep_last_logged = self.state.global_step
        model.zero_grad()

        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)

        if not args.ignore_data_skip:
            for epoch in range(epochs_trained):
                is_random_sampler = hasattr(train_dataloader, "sampler") and isinstance(
                    train_dataloader.sampler, RandomSampler
                )
                if is_torch_less_than_1_11 or not is_random_sampler:
                    for _ in train_dataloader:
                        break
                else:
                    _ = list(train_dataloader.sampler)

        for epoch in range(epochs_trained, num_train_epochs):
            if isinstance(train_dataloader, DataLoader) and isinstance(train_dataloader.sampler, DistributedSampler):
                train_dataloader.sampler.set_epoch(epoch)
            elif hasattr(train_dataloader, "dataset") and isinstance(train_dataloader.dataset, IterableDatasetShard):
                train_dataloader.dataset.set_epoch(epoch)

            if is_torch_tpu_available():
                parallel_loader = pl.ParallelLoader(train_dataloader, [_arg_device(args)]).per_device_loader(_arg_device(args))
                epoch_iterator = parallel_loader
            else:
                epoch_iterator = train_dataloader

            if _arg_past_index(args) >= 0:
                self._past = None

            steps_in_epoch = (
                len(epoch_iterator)
                if len_dataloader is not None
                else args.max_steps * _arg_grad_accum(args)
            )
            self.control = self.callback_handler.on_epoch_begin(args, self.state, self.control)

            if epoch == epochs_trained and resume_from_checkpoint is not None and steps_trained_in_current_epoch == 0:
                self._load_rng_state(resume_from_checkpoint)

            step = -1
            for step, inputs in enumerate(epoch_iterator):

                if steps_trained_in_current_epoch > 0:
                    steps_trained_in_current_epoch -= 1
                    if steps_trained_progress_bar is not None:
                        steps_trained_progress_bar.update(1)
                    if steps_trained_in_current_epoch == 0:
                        self._load_rng_state(resume_from_checkpoint)
                    continue
                elif steps_trained_progress_bar is not None:
                    steps_trained_progress_bar.close()
                    steps_trained_progress_bar = None

                if step % _arg_grad_accum(args) == 0:
                    self.control = self.callback_handler.on_step_begin(args, self.state, self.control)

                if args.trainer == "zo":
                    tr_loss_step = self.zo_step(model, inputs)
                else:
                    if (
                        ((step + 1) % _arg_grad_accum(args) != 0)
                        and args.local_rank != -1
                        and getattr(args, "_no_sync_in_gradient_accumulation", True)
                    ):
                        with model.no_sync():
                            tr_loss_step = self.training_step(model, inputs)
                    else:
                        tr_loss_step = self.training_step(model, inputs)

                if (
                    args.logging_nan_inf_filter
                    and not is_torch_tpu_available()
                    and (torch.isnan(tr_loss_step) or torch.isinf(tr_loss_step))
                ):
                    tr_loss += tr_loss / (1 + self.state.global_step - self._globalstep_last_logged)
                else:
                    tr_loss += tr_loss_step

                self.current_flos += float(self.floating_point_ops(inputs))
                if getattr(self, "deepspeed", None):
                    self.deepspeed.step()

                if (step + 1) % _arg_grad_accum(args) == 0 or (
                    steps_in_epoch <= _arg_grad_accum(args)
                    and (step + 1) == steps_in_epoch
                ):
                    if args.trainer == "zo":
                        self.zo_update(model)
                    else:
                        if args.max_grad_norm is not None and args.max_grad_norm > 0 and not getattr(self, "deepspeed", None):

                            if getattr(self, "do_grad_scaling", False):
                                if is_torch_tpu_available():
                                    gradients = xm._fetch_gradients(self.optimizer)
                                    xm.all_reduce("sum", gradients, scale=1.0 / xm.xrt_world_size())
                                self.scaler.unscale_(self.optimizer)

                            if is_sagemaker_mp_enabled() and args.fp16:
                                self.optimizer.clip_master_grads(args.max_grad_norm)
                            elif hasattr(self.optimizer, "clip_grad_norm"):
                                # Some optimizers (like the sharded optimizer) have a specific way to do gradient clipping
                                self.optimizer.clip_grad_norm(args.max_grad_norm)
                            elif hasattr(model, "clip_grad_norm_"):
                                # Some models (like FullyShardedDDP) have a specific way to do gradient clipping
                                model.clip_grad_norm_(args.max_grad_norm)
                            else:
                                # Revert to normal clipping otherwise, handling Apex or full precision
                                nn.utils.clip_grad_norm_(
                                    amp.master_params(self.optimizer) if self.use_apex else model.parameters(),
                                    args.max_grad_norm,
                                )

                        # Optimizer step
                        optimizer_was_run = True
                        if getattr(self, "deepspeed", None):
                            pass  # called outside the loop
                        elif is_torch_tpu_available():
                            if getattr(self, "do_grad_scaling", False):
                                self.scaler.step(self.optimizer)
                                self.scaler.update()
                            else:
                                xm.optimizer_step(self.optimizer)
                        elif getattr(self, "do_grad_scaling", False):
                            scale_before = self.scaler.get_scale()
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                            scale_after = self.scaler.get_scale()
                            optimizer_was_run = scale_before <= scale_after
                        else:
                            self.optimizer.step()

                        if optimizer_was_run and not getattr(self, "deepspeed", None):
                            if getattr(self, "lr_scheduler", None) is not None:
                                self.lr_scheduler.step()
                        model.zero_grad()

                    self.state.global_step += 1
                    self.state.epoch = epoch + (step + 1) / steps_in_epoch
                    self.control = self.callback_handler.on_step_end(args, self.state, self.control)

                    # self._manual_log_and_evaluate(tr_loss,model,trial,epoch,ignore_keys_for_eval,start_time,grad_norm=None)
                    self._maybe_log_save_evaluate(tr_loss, model, trial, epoch, ignore_keys_for_eval)
                else:
                    self.control = self.callback_handler.on_substep_end(args, self.state, self.control)

                if self.control.should_epoch_stop or self.control.should_training_stop:
                    break
            if step < 0:
                logger.warning(
                    "There seems to be not a single sample in your epoch_iterator, stopping training at step"
                    f" {self.state.global_step}! This is expected if you're using an IterableDataset and set"
                    f" num_steps ({max_steps}) higher than the number of available samples."
                )
                self.control.should_training_stop = True

            self.control = self.callback_handler.on_epoch_end(args, self.state, self.control)

            if DebugOption.TPU_METRICS_DEBUG in self.args.debug:
                if is_torch_tpu_available():
                    # tpu-comment: Logging debug metrics for PyTorch/XLA (compile, execute times, ops, etc.)
                    xm.master_print(met.metrics_report())
                else:
                    logger.warning(
                        "You enabled PyTorch/XLA debug metrics but you don't have a TPU "
                        "configured. Check your training configuration if this is unexpected."
                    )
            if self.control.should_training_stop:
                break

        if _arg_past_index(args) >= 0 and hasattr(self, "_past"):
            # Clean the state at the end of training
            delattr(self, "_past")

        logger.info("\n\nTraining completed. Do not forget to share your model on huggingface.co/models =)\n\n")
        if getattr(args, "load_best_model_at_end", False) and self.state.best_model_checkpoint is not None:
            # Wait for everyone to get here so we are sur the model has been saved by process 0.
            if is_torch_tpu_available():
                xm.rendezvous("load_best_model_at_end")
            elif getattr(args, "local_rank", -1) != -1 and dist.is_available() and dist.is_initialized():
                dist.barrier()
            elif is_sagemaker_mp_enabled():
                smp.barrier()

            self._load_best_model()

        # add remaining tr_loss
        self._total_loss_scalar += tr_loss.item()
        train_loss = self._total_loss_scalar / max(1, self.state.global_step)

        metrics = speed_metrics("train", start_time, num_samples=num_train_samples, num_steps=self.state.max_steps)
        self.store_flos()
        metrics["total_flos"] = self.state.total_flos
        metrics["train_loss"] = train_loss

        self.is_in_train = False

        self._memory_tracker.stop_and_update_metrics(metrics)
        logger.info(str(metrics))

        run_dir = self._get_output_dir(trial)
        checkpoints_sorted = self._sorted_checkpoints(use_mtime=False, output_dir=run_dir)

        # Delete the last checkpoint when save_total_limit=1 if it's different from the best checkpoint.
        if self.state.best_model_checkpoint is not None and self.args.save_total_limit == 1:
            for checkpoint in checkpoints_sorted:
                if checkpoint != self.state.best_model_checkpoint:
                    logger.info(f"Deleting older checkpoint [{checkpoint}] due to args.save_total_limit")
                    shutil.rmtree(checkpoint)

        self.control = self.callback_handler.on_train_end(args, self.state, self.control)

        return TrainOutput(self.state.global_step, train_loss, metrics)


    def _split_hard_easy_by_zo_volatility(
            self,
            Delta: torch.Tensor,
            hard_ratio: float = 0.5,
            easy_ratio: float = 0.3,
        ):
        sample_volatility = Delta.std(dim=0, unbiased=False)  # [B]

        B = sample_volatility.numel()
        device = sample_volatility.device

        if B == 1:
            idx = torch.zeros(1, dtype=torch.long, device=device)
            return sample_volatility, idx, idx

        hard_k = min(B, max(1, int(B * abs(hard_ratio))))
        easy_k = min(B, max(1, int(B * abs(easy_ratio))))

        sorted_idx = torch.argsort(sample_volatility, descending=True)

        if hard_ratio >= 0:
            hard_idx = sorted_idx[:hard_k]
        else:
            hard_idx = sorted_idx[-hard_k:]

        if easy_ratio >= 0:
            easy_idx = sorted_idx[-easy_k:]
        else:
            easy_idx = sorted_idx[:easy_k]

        return sample_volatility, hard_idx, easy_idx
    def _strip_meta_from_inputs(self, inputs):
        if inputs is None:
            return inputs
        inputs = dict(inputs)
        inputs.pop("sample_id", None)
        return inputs

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = self._strip_meta_from_inputs(inputs)
        try:
            return super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )
        except TypeError:
            return super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
            )
        
    def zo_perturb_parameters(self, random_seed=None, scaling_factor=1):
        """
        Perturb the parameters with random vector z.
        Input: 
        - random_seed: random seed for MeZO in-place perturbation (if it's None, we will use self.zo_random_seed)
        - scaling_factor: theta = theta + scaling_factor * z * eps
        """

        torch.manual_seed(random_seed if random_seed is not None else self.zo_random_seed)
        
        for name, param in self.named_parameters_to_optim:
            z = torch.randint(0, 2, size=param.data.size(), device=param.data.device, dtype=param.data.dtype) * 2 - 1
            param.data = param.data + scaling_factor * z * self.args.zo_eps


    def zo_forward(self, model, inputs):
        model.eval()
        if self.args.non_diff:
            return self.zo_forward_nondiff(model, inputs)

        with torch.inference_mode():
            inputs = self._prepare_inputs(inputs)
            with self.compute_loss_context_manager():
                loss, per_sample_loss = self.zo_compute_loss(model, inputs)
            if getattr(self.args, "n_gpu", 1) > 1:
                loss = loss.mean()  
        return loss.detach(), per_sample_loss.detach()


    def zo_forward_nondiff(self, model, inputs):
        """
        Get (no gradient) non-diffiable loss from the model.
        """
        model.eval()
        assert self.args.task_name == "SQuAD", "Non differentiable objective only supports SQuAD for now."
        
        tokenizer = getattr(self, "processing_class", None)
        if tokenizer is None:
            tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError(
                "Non-differentiable F1 training requires Trainer to be "
                "initialized with a tokenizer or processing_class."
            )
           
        with torch.inference_mode():
            inputs = self._prepare_inputs(inputs)
            args = self.args
            eos_token_ids = tokenizer.encode(args.eos_token, add_special_tokens=False)
            if not eos_token_ids:
                raise ValueError(
                    f"The configured eos_token {args.eos_token!r} encodes to no tokens."
                )
            generation_eos_token_ids = [eos_token_ids[-1]]
            if tokenizer.eos_token_id is not None:
                generation_eos_token_ids.append(tokenizer.eos_token_id)
            generation_eos_token_ids = list(dict.fromkeys(generation_eos_token_ids))
            
            outputs = self.model.generate(
                inputs["input_ids"], do_sample=args.sampling, temperature=args.temperature, 
                num_beams=args.num_beams, top_p=args.top_p, top_k=args.top_k, max_new_tokens=min(args.max_new_tokens, args.max_length - inputs["input_ids"].size(1)), 
                num_return_sequences=1, eos_token_id=generation_eos_token_ids,
            )
            output_text = []
            for i in range(len(outputs)):
                output_text.append(tokenizer.decode(outputs[i][inputs["input_ids"].size(1):], skip_special_tokens=True).strip())
            f1s = [f1(output_text[i], inputs["gold"][i]) for i in range(len(output_text))]

            # Keep the objective on the model/input device.  Each entry is the
            # objective of one example, analogous to per_sample_loss returned
            # by zo_compute_loss for differentiable training.
            per_sample_objective = -torch.as_tensor(
                f1s,
                dtype=torch.float32,
                device=inputs["input_ids"].device,
            )
            batch_objective = per_sample_objective.mean()
        return batch_objective.detach(), per_sample_objective.detach()
    
    def zo_compute_loss(self, model, inputs, return_outputs=False):
        model_inputs = dict(inputs)

        model_inputs = self._strip_meta_from_inputs(model_inputs)

        labels = model_inputs.get("labels", None)
        input_ids = model_inputs.get("input_ids", None)
        option_len = model_inputs.get("option_len", None)
        num_options = model_inputs.get("num_options", None)
        outputs = model(**model_inputs)

        # Save past state if needed
        if _arg_past_index(self.args) >= 0:
            self._past = outputs[_arg_past_index(self.args)]

        if isinstance(outputs, dict):
            if "logits" not in outputs:
                raise ValueError("zo_compute_loss requires outputs to contain logits.")
            logits = outputs["logits"]
        elif hasattr(outputs, "logits"):
            logits = outputs.logits
        else:
            if len(outputs) < 2:
                raise ValueError("Unable to parse logits from outputs. ")
            logits = outputs[1]

        if labels is None:
            raise ValueError("zo_compute_loss requires labels to calculate the loss for each sample.")

        if logits.ndim == 3:
            vocab_size = logits.size(-1)
            if input_ids is not None and option_len is not None:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = torch.clone(input_ids)[..., 1:].contiguous()

                pad_token_id = getattr(model.config, "pad_token_id", None)
                if pad_token_id is not None:
                    shift_labels[shift_labels == pad_token_id] = -100

                for i, cur_len in enumerate(option_len):
                    cur_len = int(cur_len.item()) if torch.is_tensor(cur_len) else int(cur_len)
                    shift_labels[i, :-cur_len] = -100

                if num_options is not None:
                    log_probs = F.log_softmax(shift_logits, dim=-1)  # [B*, T-1, V]
                    mask = shift_labels != -100

                    safe_labels = shift_labels.clone()
                    safe_labels[~mask] = 0

                    selected_log_probs = torch.gather(
                        log_probs, dim=-1, index=safe_labels.unsqueeze(-1)
                    ).squeeze(-1)  # [B*, T-1]

                    denom = mask.sum(-1).clamp_min(1)
                    option_scores = (selected_log_probs * mask).sum(-1) / denom  # [B*]

                    if torch.is_tensor(num_options):
                        num_options_list = [int(x) for x in num_options.detach().cpu().tolist()]
                    else:
                        num_options_list = [int(x) for x in num_options]

                    if any(x != num_options_list[0] for x in num_options_list):
                        per_sample_loss_list = []
                        start = 0
                        while start < len(num_options_list):
                            cur_n = num_options_list[start]
                            end = start + cur_n

                            cur_scores = option_scores[start:end].unsqueeze(0)   # [1, cur_n]
                            cur_label = labels[start:end][0].view(1).long()      # [1]

                            cur_loss = F.cross_entropy(cur_scores, cur_label, reduction="none")
                            per_sample_loss_list.append(cur_loss.squeeze(0))
                            start = end

                        per_sample_loss = torch.stack(per_sample_loss_list, dim=0)  # [num_examples]
                        loss = per_sample_loss.mean()

                    else:
                        nopt = num_options_list[0]
                        option_scores = option_scores.view(-1, nopt)          # [num_examples, nopt]
                        cls_labels = labels.view(-1, nopt)[:, 0].long()       # [num_examples]

                        per_sample_loss = F.cross_entropy(
                            option_scores, cls_labels, reduction="none"
                        )  # [num_examples]
                        loss = per_sample_loss.mean()

                else:
                    valid_mask = shift_labels != -100
                    safe_labels = shift_labels.clone()
                    safe_labels[~valid_mask] = 0

                    token_loss = F.cross_entropy(
                        shift_logits.view(-1, vocab_size),
                        safe_labels.view(-1),
                        reduction="none",
                    ).view_as(safe_labels)

                    token_loss = token_loss.masked_fill(~valid_mask, 0.0)

                    per_sample_loss = token_loss.sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1)
                    loss = token_loss.sum() / valid_mask.sum().clamp_min(1)

            elif labels.ndim == 2:
                token_logits = logits
                token_labels = labels

                valid_mask = token_labels != -100
                safe_labels = token_labels.clone()
                safe_labels[~valid_mask] = 0

                token_loss = F.cross_entropy(
                    token_logits.view(-1, vocab_size),
                    safe_labels.view(-1),
                    reduction="none",
                ).view_as(safe_labels)

                token_loss = token_loss.masked_fill(~valid_mask, 0.0)

                reduce_dims = tuple(range(1, token_loss.ndim))
                per_sample_loss = token_loss.sum(dim=reduce_dims) / valid_mask.sum(dim=reduce_dims).clamp_min(1)
                loss = token_loss.sum() / valid_mask.sum().clamp_min(1)

            else:
                raise NotImplementedError(
                    f"The token-level case where logits.shape={tuple(logits.shape)}, labels.shape={tuple(labels.shape)} are specified is not currently supported."
                )

        elif logits.ndim == 2:
            if logits.size(-1) == 1 and (
                labels.dtype in (torch.float16, torch.float32, torch.float64, torch.bfloat16)
            ):
                per_sample_loss = F.mse_loss(
                    logits.squeeze(-1), labels.float(), reduction="none"
                )
                loss = per_sample_loss.mean()

            elif labels.ndim == 1:
                per_sample_loss = F.cross_entropy(
                    logits, labels.long(), reduction="none"
                )
                loss = per_sample_loss.mean()

            else:
                per_sample_loss = F.binary_cross_entropy_with_logits(
                    logits, labels.float(), reduction="none"
                ).mean(dim=-1)
                loss = per_sample_loss.mean()

        else:
            raise NotImplementedError(
                f"The output format logits.ndim={logits.ndim} is not currently supported."
            ) 
        if return_outputs:
            return loss, per_sample_loss, outputs
        else:
            return loss, per_sample_loss


    def zo_step(self, model, inputs):
        """
        Estimate gradient by MeZO. Return the loss from f(theta + z)
        """
        args = self.args

        # What parameters to optimize 
        self.named_parameters_to_optim = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.named_parameters_to_optim.append((name, param))
        
        loss1s = []
        loss1s_samples=[]
        loss2s_samples=[]
        self.zo_random_seeds = []
        for _ in range(self.args.zo_num_queries):
            # Sample the random seed for sampling z
            self.zo_random_seed = np.random.randint(1000000000)
            self.zo_random_seeds.append(self.zo_random_seed)

            # First function evaluation
            self.zo_perturb_parameters(scaling_factor=1)
            loss1, loss1_per_sample = self.zo_forward(model, inputs)
            loss1s.append(loss1.detach())
            loss1s_samples.append(loss1_per_sample.detach())
            # Second function evaluation
            self.zo_perturb_parameters(scaling_factor=-2)
            loss2, loss2_per_sample = self.zo_forward(model, inputs)
            loss2s_samples.append(loss2_per_sample.detach())
            self.zo_perturb_parameters(scaling_factor=1) 

        loss0, loss0_per_sample = self.zo_forward(model, inputs)

        loss1s = torch.stack(loss1s).float()
        Delta = torch.stack(loss1s_samples).to(torch.float32) - torch.stack(loss2s_samples).to(torch.float32)
        g_r = Delta.mean(dim=1)   # shape: [N]
        hard_ratio = getattr(self.args, "zo_hard_ratio", 0.75)
        easy_ratio = getattr(self.args, "zo_easy_ratio", 0.5)
        sample_volatility, hard_idx, easy_idx = self._split_hard_easy_by_zo_volatility(
                Delta,
                hard_ratio=hard_ratio,
                easy_ratio=easy_ratio,
                )
        Delta_hard = Delta[:, hard_idx]   # [N, |H|]
        Delta_easy = Delta[:, easy_idx]   # [N, |E|]
        g_r_hard = Delta_hard.mean(dim=1)   # shape: [N]
        a_r_easy = Delta_easy.std(dim=1, unbiased=False)  # shape: [N]
        a_r_easy = torch.nan_to_num(a_r_easy, nan=0.0, posinf=1e6, neginf=0.0)
        hard_factor = (torch.ones_like(g_r_hard) if hard_ratio == 0.0 else torch.abs(g_r_hard))
        easy_factor = (torch.ones_like(a_r_easy) if easy_ratio == 0.0 else a_r_easy + 1e-8)
        score = hard_factor / easy_factor
        score = torch.nan_to_num(score, nan=0.0, posinf=1e6, neginf=0.0)
        tau = max(float(getattr(self.args, "zo_score_tau", 1.0)), 1e-8)
        direction_weight = torch.softmax(score / tau, dim=0)  
        projected_grad_each = g_r / (2 * self.args.zo_eps)  # shape [N]
        projected_grad = direction_weight * projected_grad_each  # shape [N]
        self.projected_grad = projected_grad.detach()  

        assert self.args.gradient_accumulation_steps == 1
        return loss0.detach()


    def zo_update(self, model):
        """
        Update the parameters with the estimated gradients.
        """
        args = self.args
        lr = float(self._get_learning_rate())
        with torch.no_grad():
            for idx, zo_random_seed in enumerate(self.zo_random_seeds):
                seed = int(zo_random_seed)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                for name, param in self.named_parameters_to_optim:
                    # Rademacher perturbation; generated on the same GPU/dtype as the parameter.
                    z = torch.randint(0, 2, size=param.data.size(), device=param.data.device, dtype=param.data.dtype).mul_(2).sub_(1)
                    grad_scalar = self.projected_grad[idx].to(device=param.data.device, dtype=param.data.dtype)
                    update = z.mul(grad_scalar)
                    if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                        update.add_(param.data, alpha=float(args.weight_decay))
                    param.data.add_(update, alpha=-lr)
        if getattr(self, "lr_scheduler", None) is not None:
            if getattr(self, "optimizer", None) is not None:
                try:
                    self.optimizer._opt_called = True
                except Exception:
                    pass
            self.lr_scheduler.step()


    def _maybe_log_save_evaluate(self, tr_loss, model, trial, epoch, ignore_keys_for_eval):
        step = self.state.global_step

        log_every = int(self.args.logging_steps) if self.args.logging_steps else 0
        eval_every = int(self.args.eval_steps) if self.args.eval_steps else 0
        save_every = int(self.args.save_steps) if self.args.save_steps else 0

        metrics = None

        should_log = (step == 1 and getattr(self.args, "logging_first_step", False)) or (
            log_every > 0 and step % log_every == 0
        )
        if should_log:
            tr_loss_scalar = self._safe_loss_scalar(tr_loss)
            step_diff = max(1, step - self._globalstep_last_logged)

            logs = {
                "loss": round(tr_loss_scalar / step_diff, 4),
                "learning_rate": self._get_learning_rate(),
                "global_step":int(self.state.global_step),
                "max_steps":int(self.state.max_steps if self.state.max_steps is not None else self.args.max_steps),
                "epoch": float(self.state.epoch) if self.state.epoch is not None else None,
            }
 
            self._total_loss_scalar += tr_loss_scalar
            self._globalstep_last_logged = step
            self.store_flos()
            tr_loss -= tr_loss

            self.log(logs)
            logger.info(str(logs))  

        should_eval = eval_every > 0 and step % eval_every == 0
        if should_eval:
            metrics = self.evaluate(ignore_keys=ignore_keys_for_eval)

            if hasattr(self, "periodic_eval_fn") and callable(self.periodic_eval_fn):
                try:
                    ext = self.periodic_eval_fn() or {}
                    metrics.update(ext)
                except Exception as e:
                    logger.warning(f"External periodic eval failed: {e}")

            logger.info(str(metrics))
            self._report_to_hp_search(trial, step, metrics)

            if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                metric_to_check = self.args.metric_for_best_model
                if not metric_to_check.startswith("eval_"):
                    metric_to_check = f"eval_{metric_to_check}"
                if metric_to_check in metrics:
                    self.lr_scheduler.step(metrics[metric_to_check])

        should_save = save_every > 0 and step % save_every == 0
        if should_save:
            self._ensure_stateful_callbacks()
            self._save_checkpoint(model, trial, metrics=metrics)
    

    def _sorted_checkpoints(self, use_mtime: bool = False, output_dir: Optional[str] = None, checkpoint_prefix: str = PREFIX_CHECKPOINT_DIR):
        """
        Compatibility fallback for Transformers versions that removed/renamed
        Trainer._sorted_checkpoints. Return checkpoint directories sorted from
        oldest/smallest step to newest/largest step, keeping best checkpoint last.
        """
        if hasattr(super(), "_sorted_checkpoints"):
            try:
                return super()._sorted_checkpoints(
                    use_mtime=use_mtime,
                    output_dir=output_dir,
                    checkpoint_prefix=checkpoint_prefix,
                )
            except TypeError:
                try:
                    return super()._sorted_checkpoints(use_mtime=use_mtime, output_dir=output_dir)
                except Exception:
                    pass
            except Exception:
                pass

        output_dir = output_dir if output_dir is not None else self.args.output_dir
        if output_dir is None or not os.path.isdir(output_dir):
            return []

        glob_checkpoints = glob.glob(os.path.join(output_dir, f"{checkpoint_prefix}-*"))

        def _checkpoint_step(path: str) -> int:
            basename = os.path.basename(path)
            match = re.match(rf"^{re.escape(checkpoint_prefix)}-(\d+)$", basename)
            if match is None:
                return -1
            return int(match.group(1))

        if use_mtime:
            ordering_and_checkpoint_path = [(os.path.getmtime(path), path) for path in glob_checkpoints]
        else:
            ordering_and_checkpoint_path = [(_checkpoint_step(path), path) for path in glob_checkpoints]

        checkpoints_sorted = [path for _, path in sorted(ordering_and_checkpoint_path)]

        # Keep the best checkpoint from being deleted first by moving it to the end.
        best_model_checkpoint = getattr(self.state, "best_model_checkpoint", None)
        if best_model_checkpoint is not None:
            best_model_checkpoint = os.path.abspath(best_model_checkpoint)
            checkpoints_abs = [os.path.abspath(path) for path in checkpoints_sorted]
            if best_model_checkpoint in checkpoints_abs:
                best_idx = checkpoints_abs.index(best_model_checkpoint)
                checkpoints_sorted.append(checkpoints_sorted.pop(best_idx))

        return checkpoints_sorted

    def _rotate_checkpoints(self, use_mtime: bool = False, output_dir: Optional[str] = None) -> None:
        """
        Compatibility fallback for Transformers versions that removed/renamed
        Trainer._rotate_checkpoints. Enforces save_total_limit while preserving
        the best checkpoint when load_best_model_at_end is used.
        """
        if hasattr(super(), "_rotate_checkpoints"):
            try:
                return super()._rotate_checkpoints(use_mtime=use_mtime, output_dir=output_dir)
            except Exception:
                pass

        save_total_limit = getattr(self.args, "save_total_limit", None)
        if save_total_limit is None or int(save_total_limit) <= 0:
            return
        save_total_limit = int(save_total_limit)

        output_dir = output_dir if output_dir is not None else self.args.output_dir
        checkpoints_sorted = self._sorted_checkpoints(use_mtime=use_mtime, output_dir=output_dir)
        if len(checkpoints_sorted) <= save_total_limit:
            return

        number_of_checkpoints_to_delete = max(0, len(checkpoints_sorted) - save_total_limit)
        checkpoints_to_be_deleted = checkpoints_sorted[:number_of_checkpoints_to_delete]

        for checkpoint in checkpoints_to_be_deleted:
            if os.path.isdir(checkpoint):
                logger.info(f"Deleting older checkpoint [{checkpoint}] due to args.save_total_limit")
                shutil.rmtree(checkpoint, ignore_errors=True)

    def _save_checkpoint(self, model, trial, metrics=None):
        checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        run_dir = self._get_output_dir(trial=trial)
        output_dir = os.path.join(run_dir, checkpoint_folder)
        os.makedirs(output_dir, exist_ok=True)

        self.save_model(output_dir, _internal_call=True)

        if _arg_should_save(self.args) and self.optimizer is not None:
            torch.save(self.optimizer.state_dict(), os.path.join(output_dir, OPTIMIZER_NAME))
        if _arg_should_save(self.args) and self.lr_scheduler is not None:
            torch.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, SCHEDULER_NAME))

        if getattr(self, "do_grad_scaling", False) and getattr(self, "scaler", None) is not None:
            torch.save(self.scaler.state_dict(), os.path.join(output_dir, SCALER_NAME))
        if metrics is not None and self.args.metric_for_best_model is not None:
            metric_to_check = self.args.metric_for_best_model
            if not metric_to_check.startswith("eval_"):
                metric_to_check = f"eval_{metric_to_check}"

            if metric_to_check in metrics:
                metric_value = metrics[metric_to_check]
                operator = np.greater if self.args.greater_is_better else np.less

                if (
                    self.state.best_metric is None
                    or self.state.best_model_checkpoint is None
                    or operator(metric_value, self.state.best_metric)
                ):
                    self.state.best_metric = metric_value
                    self.state.best_model_checkpoint = output_dir

        if _arg_should_save(self.args):
            self.state.save_to_json(os.path.join(output_dir, TRAINER_STATE_NAME))

        rng_states = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "cpu": torch.random.get_rng_state(),
        }
        if torch.cuda.is_available():
            rng_states["cuda"] = (
                torch.cuda.random.get_rng_state_all()
                if getattr(self.args, "local_rank", -1) == -1 else torch.cuda.random.get_rng_state()
            )

        torch.save(rng_states, os.path.join(output_dir, "rng_state.pth"))

        if _arg_should_save(self.args):
            self._rotate_checkpoints(use_mtime=True, output_dir=run_dir)

    def _set_signature_columns_if_needed(self):
        """
        We overload this function for non-differentiable objective training to pass "gold" -- the gold text for the task
        """
        if self._signature_columns is None:
            # Inspect model forward signature to keep only the arguments it accepts.
            signature = inspect.signature(self.model.forward)
            self._signature_columns = list(signature.parameters.keys())
            # Labels may be named label or label_ids, the default data collator handles that.
            self._signature_columns += list(set(["label", "label_ids"] + self.label_names))
            self._signature_columns += ["gold"]

    
    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        """
        We overload this function to fix an FSDP saving bug (before fix, it will likely cause OOM) 
        """

        if output_dir is None:
            output_dir = self.args.output_dir

        if is_torch_tpu_available():
            self._save_tpu(output_dir)
        elif is_sagemaker_mp_enabled():
            # Calling the state_dict needs to be done on the wrapped model and on all processes.
            os.makedirs(output_dir, exist_ok=True)
            state_dict = self.model_wrapped.state_dict()
            if _arg_should_save(self.args):
                self._save(output_dir, state_dict=state_dict)
            if IS_SAGEMAKER_MP_POST_1_10:
                # 'user_content.pt' indicates model state_dict saved with smp >= 1.10
                Path(os.path.join(output_dir, "user_content.pt")).touch()
        elif (
            getattr(self, "is_fsdp_enabled", False)
            or getattr(self, "is_fsdp_xla_enabled", False)
            or getattr(self, "fsdp", None) is not None
        ):
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig
            full_state_dict_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)

            # Fix the FSDP loading bug
            with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, full_state_dict_config):
                state_dict = self.model.state_dict()
            # state_dict = self.model.state_dict()

            if _arg_should_save(self.args):
                self._save(output_dir, state_dict=state_dict)
        elif getattr(self, "deepspeed", None):
            # this takes care of everything as long as we aren't under zero3
            if _arg_should_save(self.args):
                self._save(output_dir)

            if is_deepspeed_zero3_enabled():
                # It's too complicated to try to override different places where the weights dump gets
                # saved, so since under zero3 the file is bogus, simply delete it. The user should
                # either user deepspeed checkpoint to resume or to recover full weights use
                # zero_to_fp32.py stored in the checkpoint.
                if _arg_should_save(self.args):
                    file = os.path.join(output_dir, WEIGHTS_NAME)
                    if os.path.isfile(file):
                        # logger.info(f"deepspeed zero3: removing {file}, see zero_to_fp32.py to recover weights")
                        os.remove(file)

                # now save the real model if stage3_gather_16bit_weights_on_model_save=True
                # if false it will not be saved.
                # This must be called on all ranks
                if not self.deepspeed.save_16bit_model(output_dir, WEIGHTS_NAME):
                    logger.warning(
                        "deepspeed.save_16bit_model didn't save the model, since"
                        " stage3_gather_16bit_weights_on_model_save=false. Saving the full checkpoint instead, use"
                        " zero_to_fp32.py to recover weights"
                    )
                    self.deepspeed.save_checkpoint(output_dir)

        elif _arg_should_save(self.args):
            self._save(output_dir)

        # Push to the Hub when `save_model` is called by the user.
        if getattr(self.args, "push_to_hub", False) and not _internal_call:
            self.push_to_hub(commit_message="Model save")
    