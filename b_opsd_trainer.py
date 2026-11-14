import os
import json
import random
import textwrap
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict, deque
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from accelerate import PartialState
from accelerate.utils import DistributedType, broadcast_object_list, gather_object, is_peft_model
from datasets import Dataset, IterableDataset
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import SequentialSampler
from transformers.data.data_collator import DataCollator
from transformers.feature_extraction_utils import FeatureExtractionMixin
from transformers.generation.configuration_utils import GenerationConfig
from transformers.image_processing_utils import BaseImageProcessor
from transformers.integrations.integration_utils import is_wandb_available
from transformers.modeling_utils import PreTrainedModel
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer_callback import TrainerCallback, TrainerControl, TrainerState
from transformers.trainer_utils import EvalPrediction
from transformers.utils import (
    is_flash_attn_2_available,
    is_liger_kernel_available,
    is_peft_available,
    is_rich_available,
)

from trl.data_utils import is_conversational, maybe_convert_to_chatml, pack_dataset, truncate_dataset
from trl.extras.profiling import profiling_decorator
from trl.extras.vllm_client import VLLMClient
from trl.import_utils import is_vllm_available
from trl.models import prepare_deepspeed
from trl.models.utils import unwrap_model_for_generation
from trl.trainer.sft_trainer import SFTTrainer
from trl.trainer.utils import (
    DataCollatorForChatML,
    disable_dropout_in_model,
    empty_cache,
    ensure_master_addr_port,
    pad,
)
from trl.experimental.gold.gold_config import GOLDConfig
from data_collator import SelfDistillationDataCollator


if is_peft_available():
    from peft import PeftConfig

if is_wandb_available():
    import wandb

if is_vllm_available():
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

if is_rich_available():
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text


class ProblemBriefDataCollator:
    """Build student prompts and carry raw problems for base-model brief conditioning."""

    def __init__(self, tokenizer, max_length=2048, student_thinking=False):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.student_thinking = student_thinking
        self.tokenizer.padding_side = "left"

    def __call__(self, features):
        student_prompts = []
        problems = []
        for feature in features:
            problem = str(feature["problem"])
            problems.append(problem)
            user_message = (
                f"Problem: {problem}\n\n"
                "Please reason step by step, and put your final answer within \\boxed{}."
            )
            student_prompts.append(
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_message}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.student_thinking,
                )
            )

        encoded_no_pad = self.tokenizer(
            student_prompts,
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )
        prompt_lengths = [len(ids) for ids in encoded_no_pad["input_ids"]]
        max_prompt_len = max(prompt_lengths)
        encoded = self.tokenizer(
            student_prompts,
            padding="max_length",
            truncation=True,
            max_length=max_prompt_len,
            return_tensors="pt",
        )
        return {
            "student_prompts": encoded["input_ids"],
            "student_prompt_attention_mask": encoded["attention_mask"],
            "student_prompt_length": max_prompt_len,
            "student_prompt_lengths_per_example": torch.tensor(prompt_lengths),
            "problems": problems,
        }


class EMAUpdateCallback(TrainerCallback):
    """Update EMA teacher weights after each optimizer step."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        # Only update when the optimizer actually stepped (end of a gradient accumulation cycle)
        if self.trainer.use_ema_teacher and self.trainer.accelerator.sync_gradients:
            self.trainer._update_ema()


class GOLDVLLMSyncCallback(TrainerCallback):
    """Sync the model weights to vLLM after training steps when it's safe to do so."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """Sync weights after training step when DeepSpeed is stable."""
        if (
            self.trainer.use_vllm
            and state.global_step != self.trainer._last_vllm_sync_step
            and state.global_step % self.trainer.vllm_sync_frequency == 0
        ):
            # Check if this is a step where gradients are synchronized
            # This happens at the end of gradient accumulation cycles
            if (
                hasattr(self.trainer.accelerator, "sync_gradients")
                and self.trainer.accelerator.sync_gradients
            ):
                self.trainer._move_model_to_vllm()
                self.trainer._last_vllm_sync_step = state.global_step


class ProblemBriefCheckpointRefreshCallback(TrainerCallback):
    """Regenerate problem briefs from each policy checkpoint after it is saved."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        # When resuming, model weights and TrainerState are restored before this callback.
        if state.global_step > 0:
            self.trainer.refresh_problem_briefs_from_checkpoint(state.global_step)

    def on_save(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        self.trainer.refresh_problem_briefs_from_checkpoint(state.global_step)


class OPSDTrainer(SFTTrainer):
    _tag_names = ["trl", "opsd"]
    _name = "OPSD"

    def __init__(
        self,
        model: PreTrainedModel | nn.Module | str | None = None,
        args: GOLDConfig | None = None,
        data_collator: DataCollator | None = None,  # type: ignore
        train_dataset: Dataset | None = None,
        eval_dataset: Dataset | dict[str, Dataset] | None = None,
        processing_class: (
            PreTrainedTokenizerBase | BaseImageProcessor | FeatureExtractionMixin | ProcessorMixin | None
        ) = None,
        compute_metrics: Callable[[EvalPrediction], dict] | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None),
        preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        peft_config: Optional["PeftConfig"] = None,
        use_thinking_machines_loss: bool = False,
        fixed_teacher: bool = False,
        reason_first: bool = False,
        top_k_loss: int | None = None,
        jsd_token_clip: float | None = None,
        use_ema_teacher: bool = False,
        ema_decay: float = 0.999,
        student_thinking: bool = False,
        teacher_thinking: bool = True,
        use_problem_brief: bool = False,
        problem_brief_cache_path: str | None = None,
        problem_brief_max_tokens: int = 30720,
        problem_brief_temperature: float = 0.0,
        problem_brief_top_p: float = 1.0,
        problem_brief_top_k: int | None = None,
        save_problem_brief_intermediates: bool = False,
        problem_brief_source: str = "base_model",
        problem_brief_deepseek_model: str = "deepseek-v4-flash",
        problem_brief_deepseek_base_url: str = "https://api.deepseek.com",
        problem_brief_deepseek_concurrency: int = 32,
        problem_brief_external_model: str = "Qwen3-30B-A3B",
        problem_brief_external_base_url: str = "http://10.8.176.57:22302/v1",
        problem_brief_external_api_key: str | None = None,
        problem_brief_external_concurrency: int = 16,
        problem_brief_external_thinking: bool = True,
        refresh_problem_briefs_on_save: bool = False,
        problem_brief_refresh_cache_dir: str | None = None,
    ):
        self.model_name_or_path = model if isinstance(model, str) else model.config._name_or_path
        self.model_revision = getattr(args, "student_model_revision", None)
        if isinstance(model, str) and self.model_revision is not None:
            args.model_init_kwargs = args.model_init_kwargs or {}
            args.model_init_kwargs.setdefault("revision", self.model_revision)

        # Custom data collator for self-distillation
        if data_collator is None:
            if use_problem_brief:
                data_collator = ProblemBriefDataCollator(
                    tokenizer=processing_class,
                    max_length=args.max_length,
                    student_thinking=student_thinking,
                )
            else:
                data_collator = SelfDistillationDataCollator(
                    tokenizer=processing_class,
                    max_length=args.max_length,
                    reason_first=reason_first,
                    student_thinking=student_thinking,
                    teacher_thinking=teacher_thinking,
                )

        super().__init__(
            model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
            peft_config=peft_config,
        )

        if args.disable_dropout:
            disable_dropout_in_model(self.model)

        self.lmbda = args.lmbda
        self.beta = args.beta
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.seq_kd = args.seq_kd
        self.use_thinking_machines_loss = use_thinking_machines_loss
        self.fixed_teacher = fixed_teacher
        self.reason_first = reason_first
        self.top_k_loss = top_k_loss
        self.jsd_token_clip = jsd_token_clip
        self.use_ema_teacher = use_ema_teacher
        self.ema_decay = ema_decay
        self._ema_params = None  # lazily initialized on first optimizer step
        self.student_thinking = student_thinking
        self.teacher_thinking = teacher_thinking
        if problem_brief_source not in {"base_model", "deepseek", "openai_compatible"}:
            raise ValueError("problem_brief_source must be base_model, deepseek, or openai_compatible")
        self.problem_brief_source = problem_brief_source
        self.problem_brief_deepseek_model = problem_brief_deepseek_model
        self.problem_brief_deepseek_base_url = problem_brief_deepseek_base_url
        self.problem_brief_deepseek_concurrency = max(1, int(problem_brief_deepseek_concurrency))
        self._problem_brief_deepseek_client = None
        self.problem_brief_external_model = problem_brief_external_model
        self.problem_brief_external_base_url = problem_brief_external_base_url
        self.problem_brief_external_api_key = problem_brief_external_api_key
        # The external service accepts at most 20 concurrent requests; keep a
        # safety margin and cap direct trainer usage at 16 as well.
        self.problem_brief_external_concurrency = min(16, max(1, int(problem_brief_external_concurrency)))
        self.problem_brief_external_thinking = bool(problem_brief_external_thinking)
        self._problem_brief_external_client = None
        self.use_problem_brief = use_problem_brief
        self.problem_brief_max_tokens = int(problem_brief_max_tokens)
        self.problem_brief_temperature = float(problem_brief_temperature)
        self.problem_brief_top_p = problem_brief_top_p
        self.problem_brief_top_k = problem_brief_top_k
        self.save_problem_brief_intermediates = save_problem_brief_intermediates
        self._problem_brief_cache = {}
        self.refresh_problem_briefs_on_save = bool(refresh_problem_briefs_on_save)
        if self.refresh_problem_briefs_on_save and problem_brief_source != "base_model":
            raise ValueError("Checkpoint brief refresh requires problem_brief_source=base_model.")
        self._problem_brief_initial_cache_path = (
            Path(problem_brief_cache_path) if problem_brief_cache_path else None
        )
        self._problem_brief_refresh_cache_dir = (
            Path(problem_brief_refresh_cache_dir)
            if problem_brief_refresh_cache_dir
            else Path(self.args.output_dir) / "problem_brief_checkpoint_cache"
        )
        self._problem_brief_refresh_dataset = None
        self._problem_brief_refresh_max_examples = None
        self._problem_brief_refresh_batch_size = None
        self._problem_brief_examples_per_step = None
        self._problem_brief_source_checkpoint = None
        self._problem_brief_generate_from_current_policy = False
        self._last_problem_brief_refresh_step = None
        self.problem_brief_allow_source_model_mismatch = (
            os.environ.get("PROBLEM_BRIEF_ALLOW_SOURCE_MODEL_MISMATCH", "0") == "1"
        )
        self._problem_brief_cache_path = self._problem_brief_initial_cache_path
        self._problem_brief_write_count = 0
        if self._problem_brief_cache_path is not None:
            self._load_problem_brief_cache(self._problem_brief_cache_path)
            self._problem_brief_cache_path.parent.mkdir(parents=True, exist_ok=True)
            print(
                f"Loaded {len(self._problem_brief_cache)} problem briefs from "
                f"{self._problem_brief_cache_path}"
            )
        if self.use_problem_brief:
            print(f"\n{'='*80}")
            print("PROBLEM BRIEF MODE ENABLED")
            print(f"Teacher scores student rollouts conditioned on {self.problem_brief_source} problem briefs.")
            print(f"{'='*80}\n")

        # Validate fixed_teacher option
        if self.fixed_teacher and peft_config is None:
            raise ValueError(
                "fixed_teacher=True requires a PEFT config (use_peft=True). "
                "The fixed teacher is implemented by disabling LoRA adapters during teacher forward passes."
            )

        if self.use_ema_teacher and self.fixed_teacher:
            raise ValueError(
                "use_ema_teacher=True and fixed_teacher=True are mutually exclusive teacher strategies."
            )

        if self.use_ema_teacher:
            self.add_callback(EMAUpdateCallback(self))
            print(f"\n{'='*80}")
            print("EMA TEACHER MODE ENABLED")
            print(f"EMA decay: {self.ema_decay}")
            print("Teacher is an exponential moving average of the student weights.")
            print("EMA parameters are initialized on the first optimizer step.")
            print(f"{'='*80}\n")

        if self.fixed_teacher:
            print(f"\n{'='*80}")
            print("FIXED TEACHER MODE ENABLED")
            print("Teacher will use the initial policy (base model without LoRA adapters)")
            print("Student will update with LoRA adapters")
            print(f"{'='*80}\n")

        if self.reason_first:
            print(f"\n{'='*80}")
            print("REASON FIRST MODE ENABLED")
            print("Teacher will first reason about the privileged solution, then evaluate student's response")
            print(f"{'='*80}\n")

        # Track per-step loss statistics for on/off-policy batches (used in logging)
        self._on_policy_loss_total = 0.0
        self._off_policy_loss_total = 0.0
        self._on_policy_step_equiv = 0.0
        self._off_policy_step_equiv = 0.0

        self.use_transformers_paged = args.use_transformers_paged or False

        # Track generation outputs for saving
        self._generation_outputs_buffer = []
        self._generation_save_frequency = 5  # Save every 5 steps

        self.generation_config = GenerationConfig(
            max_new_tokens=args.max_completion_length,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=True,
            top_k=args.top_k,
            pad_token_id=self.processing_class.pad_token_id,
            use_cache=True,
        )
        if (
            hasattr(self.model.generation_config, "eos_token_id")
            and self.model.generation_config.eos_token_id is not None
        ):
            self.generation_config.eos_token_id = self.model.generation_config.eos_token_id

        # Generation config for reasoning phase (when reason_first=True)
        max_reasoning_length = getattr(args, "max_reasoning_length", 4096)
        self.reasoning_generation_config = GenerationConfig(
            max_new_tokens=max_reasoning_length,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=True,
            top_k=args.top_k,
            pad_token_id=self.processing_class.pad_token_id,
            use_cache=True,
        )
        if (
            hasattr(self.model.generation_config, "eos_token_id")
            and self.model.generation_config.eos_token_id is not None
        ):
            self.reasoning_generation_config.eos_token_id = self.model.generation_config.eos_token_id

        # Initialize the metrics
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._total_train_tokens = 0
        self.log_completions = args.log_completions
        self.log_completion_steps = args.log_completions_steps
        self.wandb_log_unique_prompts = args.wandb_log_unique_prompts
        self.num_completions_to_print = args.num_completions_to_print
        # maxlen is set to the total number of forward passes per step. This value of `maxlen` ensures we log only the
        # final optimization step.
        maxlen = self.accelerator.num_processes * args.per_device_train_batch_size * args.steps_per_generation
        self._textual_logs = {
            "prompt": deque(maxlen=maxlen),
            "completion": deque(maxlen=maxlen),
            "rewards": defaultdict(lambda: deque(maxlen=maxlen)),
            "advantages": deque(maxlen=maxlen),
        }

        self.use_vllm = args.use_vllm
        if self.use_vllm:
            if not is_vllm_available():
                raise ImportError(
                    "vLLM is not available and use_vllm is set to True. Please install vLLM with "
                    "`pip install vllm` to use it."
                )
            self.vllm_mode = args.vllm_mode
            self.vllm_tensor_parallel_size = args.vllm_tensor_parallel_size
            self.vllm_gpu_memory_utilization = args.vllm_gpu_memory_utilization
            self.vllm_enable_sleep_mode = args.vllm_enable_sleep_mode
            if self.vllm_mode == "server":
                if self.accelerator.is_main_process:
                    self.vllm_client = VLLMClient(
                        host=args.vllm_server_host,
                        server_port=args.vllm_server_port,
                        connection_timeout=args.vllm_server_timeout,
                    )
                    self.vllm_client.init_communicator()
            elif self.vllm_mode == "colocate":
                student_model_name_or_path = self.model_name_or_path

                # Make sure tensor_parallel_size divides world size evenly
                if not self.accelerator.num_processes % self.vllm_tensor_parallel_size == 0:
                    raise ValueError(
                        f"vllm_tensor_parallel_size ({self.vllm_tensor_parallel_size}) must divide world size "
                        f"({self.accelerator.num_processes}) evenly."
                    )

                if self.vllm_tensor_parallel_size > 1:
                    # Create subgroups of ranks for TP
                    self.vllm_tp_group, _ = torch.distributed.new_subgroups_by_enumeration(
                        [
                            list(
                                range(
                                    i * self.vllm_tensor_parallel_size,
                                    (i + 1) * self.vllm_tensor_parallel_size,
                                )
                            )
                            for i in range(self.accelerator.num_processes // self.vllm_tensor_parallel_size)
                        ]
                    )

                # vLLM requires the environment variables to be set for distributed training.
                os.environ["RANK"] = str(self.accelerator.process_index)
                os.environ["LOCAL_RANK"] = str(self.accelerator.local_process_index)
                os.environ["WORLD_SIZE"] = str(self.accelerator.num_processes)
                ensure_master_addr_port()

                self.vllm_engine = LLM(
                    model=student_model_name_or_path,
                    revision=self.model_revision,
                    tensor_parallel_size=self.vllm_tensor_parallel_size,
                    gpu_memory_utilization=self.vllm_gpu_memory_utilization,
                    max_num_seqs=self.args.per_device_train_batch_size
                    * self.args.gradient_accumulation_steps,
                    max_model_len=args.max_length,
                    distributed_executor_backend="external_launcher",
                    # Feed identical seed for tp groups to ensure sampling results are the same across workers
                    seed=self.accelerator.process_index // self.vllm_tensor_parallel_size,
                    enable_sleep_mode=self.vllm_enable_sleep_mode,
                )

                if self.vllm_enable_sleep_mode:
                    self.vllm_engine.sleep(level=2)

                # When using vLLM, the main process is responsible for loading the model weights. This can cause process
                # desynchronization and seems to lead to DeepSpeed hanging during initialization. To prevent this, we
                # synchronize all processes after vLLM has been fully initialized.
                self.accelerator.wait_for_everyone()
            else:
                raise ValueError(f"Unknown vllm_mode: {self.vllm_mode}")
            self.vllm_guided_decoding_regex = args.vllm_guided_decoding_regex
            self.vllm_sync_frequency = args.vllm_sync_frequency
            self._last_vllm_sync_step = -1

            self.add_callback(GOLDVLLMSyncCallback(self))

        if self.use_problem_brief and self.refresh_problem_briefs_on_save:
            self.add_callback(ProblemBriefCheckpointRefreshCallback(self))

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        required_columns = [
            "problem",
            "solution",
        ]
        if self._signature_columns is None:
            self._signature_columns = required_columns
        else:
            for column in required_columns:
                if column not in self._signature_columns:
                    self._signature_columns.append(column)

    def _get_train_sampler(self, train_dataset=None):
        if self.use_problem_brief:
            return SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)
        return super()._get_train_sampler(train_dataset)

    @staticmethod
    def generalized_jsd_loss(
        student_logits,
        teacher_logits,
        labels=None,
        beta=0.5,
        temperature=1.0,
        reduction="batchmean",
        logits_are_probs=False,
        top_k=None,
        token_clip=None,
    ):
        """
        Compute the generalized Jensen-Shannon Divergence loss for knowledge distillation using F.kl_div. See Eq. (1)
        of https://huggingface.co/papers/2306.13649 for the definition.

        Args:
            student_logits:
                Tensor of shape (batch_size, sequence_length, vocab_size)
            teacher_logits:
                Tensor of shape (batch_size, sequence_length, vocab_size)
            labels:
                Tensor of shape (batch_size, sequence_length) with -100 for padding tokens to ignore when computing
                loss
            beta:
                Interpolation coefficient between 0 and 1 (default: 0.5)
            temperature:
                Softmax temperature (default: 1.0)
            reduction:
                Specifies the reduction to apply to the output (default: 'batchmean')
            top_k:
                If set, restricts the loss to only the top-k tokens of the teacher distribution. Both student and
                teacher distributions are renormalized over these k tokens before computing JSD. This reduces memory
                and focuses distillation on the teacher's most probable tokens. (default: None = full vocabulary)
            token_clip:
                if set, clips per-token divergence values to this maximum before reduction. Prevents style tokens from dominating the gradient signal over math tokens.

        Returns:
            loss: Scalar tensor with the generalized JSD loss
        """

        if logits_are_probs:
            student_log_probs = torch.log(student_logits.clamp_min(1e-8))
            teacher_log_probs = torch.log(teacher_logits.clamp_min(1e-8))
        else:
            # Apply temperature scaling to logits before computing probabilities
            student_logits = student_logits / temperature
            teacher_logits = teacher_logits / temperature

            if top_k is not None and top_k > 0:
                # Restrict to top-k tokens of the teacher distribution and renormalize.
                # Shape: [batch, seq_len, top_k]
                _, top_k_indices = torch.topk(teacher_logits, k=top_k, dim=-1)
                student_logits = torch.gather(student_logits, dim=-1, index=top_k_indices)
                teacher_logits = torch.gather(teacher_logits, dim=-1, index=top_k_indices)

            # Compute log probabilities for student and probabilities for teacher
            student_log_probs = F.log_softmax(student_logits, dim=-1)
            teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)

        if beta == 0:
            jsd = F.kl_div(student_log_probs, teacher_log_probs, reduction="none", log_target=True)
        elif beta == 1:
            jsd = F.kl_div(teacher_log_probs, student_log_probs, reduction="none", log_target=True)
        else:
            # Compute the log of the mixture distribution
            # log(a + b) = log(exp(log(a)) + exp(log(b))) -> for mixture
            beta = torch.tensor(beta, dtype=student_log_probs.dtype, device=student_log_probs.device)
            mixture_log_probs = torch.logsumexp(
                torch.stack([student_log_probs + torch.log1p(-beta), teacher_log_probs + torch.log(beta)]),
                dim=0,
            )

            # Compute KL divergences using F.kl_div
            # PyTorch differs from the standard mathematical definition, so the order of the probability distributions is swapped compared to that defined in the paper.
            kl_teacher = F.kl_div(mixture_log_probs, teacher_log_probs, reduction="none", log_target=True)
            kl_student = F.kl_div(mixture_log_probs, student_log_probs, reduction="none", log_target=True)

            # Compute the Generalized Jensen-Shannon Divergence
            jsd = beta * kl_teacher + (1 - beta) * kl_student

        # Match OPSD's baseline exactly: clip each signed vocabulary contribution
        # before reducing over the vocabulary dimension.
        if token_clip is not None:
            jsd = jsd.clamp(max=token_clip)

        # Keep the vocabulary axis through masking/reduction, as in the baseline.
        # This also preserves its behavior for reduction="mean" and "none".
        # Masking
        if labels is not None:
            mask = labels != -100
            jsd = jsd[mask]

        # Apply reduction
        if reduction == "batchmean":
            return jsd.sum() / mask.sum() if labels is not None else jsd.sum() / jsd.size(0)
        elif reduction == "sum":
            return jsd.sum()
        elif reduction == "mean":
            return jsd.mean()
        else:
            return jsd

    def _update_ema(self):
        """Update EMA parameters after an optimizer step.

        On the very first call this lazily initializes the EMA state as an exact copy of the
        current (trainable) model parameters, then returns without applying a decay step.
        Subsequent calls apply: ema = decay * ema + (1 - decay) * student.

        Only trainable parameters are tracked (i.e. LoRA adapter weights for PEFT models,
        or all parameters for full fine-tuning).

        ZeRO-3 note: with ZeRO-3 each rank only holds a shard of every parameter.
        We use `deepspeed.zero.GatheredParameters` (read-only, modifier_rank=None) so that
        every rank sees the full parameter tensor when snapshotting / updating the EMA.
        The EMA tensors are therefore full-sized copies, which is also required by
        `_ema_teacher_context` when it swaps the gathered student weights with EMA values.
        """
        decay = self.ema_decay
        unwrapped = self.accelerator.unwrap_model(self.model)

        # Detect ZeRO-3 (same pattern used elsewhere in this file)
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3

        if zero_stage_3:
            import deepspeed

            trainable = [(name, param) for name, param in unwrapped.named_parameters() if param.requires_grad]
            params_list = [p for _, p in trainable]

            # modifier_rank=None → read-only gather; original partitions are restored on exit.
            with deepspeed.zero.GatheredParameters(params_list):
                if self._ema_params is None:
                    self._ema_params = {name: param.data.clone().detach() for name, param in trainable}
                    n_tensors = len(self._ema_params)
                    n_params = sum(p.numel() for p in self._ema_params.values())
                    print(
                        f"\nEMA teacher initialized: {n_tensors} tensors, {n_params:,} parameters "
                        f"(decay={decay})"
                    )
                    return  # first call = initialization only, no decay update

                for name, param in trainable:
                    if name not in self._ema_params:
                        continue
                    ema = self._ema_params[name]
                    if ema.device != param.data.device:
                        ema = ema.to(param.data.device)
                        self._ema_params[name] = ema
                    ema.mul_(decay).add_(param.data, alpha=1.0 - decay)
        else:
            if self._ema_params is None:
                # Lazy init: snapshot the current weights as the initial EMA state.
                self._ema_params = {
                    name: param.data.clone().detach()
                    for name, param in unwrapped.named_parameters()
                    if param.requires_grad
                }
                n_tensors = len(self._ema_params)
                n_params = sum(p.numel() for p in self._ema_params.values())
                print(
                    f"\nEMA teacher initialized: {n_tensors} tensors, {n_params:,} parameters "
                    f"(decay={decay})"
                )
                return  # first call = initialization only, no decay update

            for name, param in unwrapped.named_parameters():
                if not param.requires_grad or name not in self._ema_params:
                    continue
                ema = self._ema_params[name]
                # Move EMA buffer to the same device as the live param (handles multi-GPU setups)
                if ema.device != param.data.device:
                    ema = ema.to(param.data.device)
                    self._ema_params[name] = ema
                ema.mul_(decay).add_(param.data, alpha=1.0 - decay)

    @contextmanager
    def _ema_teacher_context(self, model):
        """Context manager that temporarily loads EMA weights for the teacher forward pass.

        Swaps `param.data` of every tracked (trainable) parameter with its EMA counterpart,
        runs the body (teacher forward), then restores the student weights unconditionally.
        Safe to use inside `torch.no_grad()`.  If EMA has not been initialized yet (step 0),
        this is a no-op and the current student weights are used instead.

        ZeRO-3 note: direct `param.data` assignment bypasses ZeRO-3's shard lifecycle and
        corrupts its internal state, causing size-mismatch errors during gradient-checkpoint
        recomputation.  When ZeRO-3 is active we therefore wrap the swap inside
        `deepspeed.zero.GatheredParameters` so the parameters are fully materialised on every
        rank before we touch them, and ZeRO-3 re-partitions cleanly when the context exits.
        """
        if self._ema_params is None:
            yield  # EMA not yet initialized; fall back to current weights
            return

        unwrapped = self.accelerator.unwrap_model(model)

        # Detect ZeRO-3 (same pattern used elsewhere in this file)
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3

        if zero_stage_3:
            import deepspeed

            name_to_param = {
                name: param
                for name, param in unwrapped.named_parameters()
                if param.requires_grad and name in self._ema_params
            }
            params_list = list(name_to_param.values())

            # modifier_rank=0 causes ZeRO-3 to re-partition from rank-0's param.data on exit,
            # which will be the restored student weights.
            with deepspeed.zero.GatheredParameters(params_list, modifier_rank=0):
                saved = {}
                for name, param in name_to_param.items():
                    ema = self._ema_params[name]
                    if ema.device != param.data.device:
                        ema = ema.to(param.data.device)
                        self._ema_params[name] = ema
                    saved[name] = param.data.clone()
                    param.data.copy_(ema)
                try:
                    yield
                finally:
                    for name, param in name_to_param.items():
                        if name in saved:
                            param.data.copy_(saved[name])
        else:
            saved = {}
            for name, param in unwrapped.named_parameters():
                if not param.requires_grad or name not in self._ema_params:
                    continue
                ema = self._ema_params[name]
                if ema.device != param.data.device:
                    ema = ema.to(param.data.device)
                    self._ema_params[name] = ema
                saved[name] = param.data
                param.data = ema
            try:
                yield
            finally:
                for name, param in unwrapped.named_parameters():
                    if name in saved:
                        param.data = saved[name]

    def _repack_for_loss(self, inputs):
        """Repack generated batches as [real prompt][completion][right padding].

        Rollout generation uses left-padded prompts, but loss forwards should not
        inherit that layout.  Student and teacher prompts have different lengths,
        so this also returns the per-example logit positions that predict each
        shared completion token.
        """
        device = inputs["student_input_ids"].device
        dtype = inputs["student_input_ids"].dtype
        pad_token_id = self.processing_class.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.processing_class.eos_token_id or 0

        student_prompt_width = int(inputs["student_prompt_length"])
        teacher_prompt_width = int(inputs["teacher_prompt_length"])
        student_prompts, teacher_prompts, completions = [], [], []
        for row in range(inputs["student_input_ids"].shape[0]):
            student_mask = inputs["student_attention_mask"][row, :student_prompt_width].bool()
            teacher_mask = inputs["teacher_attention_mask"][row, :teacher_prompt_width].bool()
            completion_mask = inputs["labels"][row].ne(-100)
            student_prompts.append(inputs["student_input_ids"][row, :student_prompt_width][student_mask])
            teacher_prompts.append(inputs["teacher_input_ids"][row, :teacher_prompt_width][teacher_mask])
            completions.append(inputs["student_input_ids"][row][completion_mask])

        batch_size = len(completions)
        max_completion = max(x.numel() for x in completions)
        max_student_total = max(p.numel() + c.numel() for p, c in zip(student_prompts, completions))
        max_teacher_total = max(p.numel() + c.numel() for p, c in zip(teacher_prompts, completions))

        def allocate(width):
            ids = torch.full((batch_size, width), pad_token_id, dtype=dtype, device=device)
            mask = torch.zeros((batch_size, width), dtype=torch.long, device=device)
            return ids, mask

        student_ids, student_attention = allocate(max_student_total)
        teacher_ids, teacher_attention = allocate(max_teacher_total)
        sampled_ids = torch.full(
            (batch_size, max_completion), pad_token_id, dtype=dtype, device=device
        )
        completion_labels = torch.full_like(sampled_ids, -100)
        student_positions = torch.zeros_like(sampled_ids)
        teacher_positions = torch.zeros_like(sampled_ids)

        for row, (student_prompt, teacher_prompt, completion) in enumerate(
            zip(student_prompts, teacher_prompts, completions)
        ):
            sl, tl, cl = student_prompt.numel(), teacher_prompt.numel(), completion.numel()
            student_sequence = torch.cat((student_prompt, completion))
            teacher_sequence = torch.cat((teacher_prompt, completion))
            student_ids[row, : sl + cl] = student_sequence
            teacher_ids[row, : tl + cl] = teacher_sequence
            student_attention[row, : sl + cl] = 1
            teacher_attention[row, : tl + cl] = 1
            sampled_ids[row, :cl] = completion
            completion_labels[row, :cl] = completion
            student_positions[row, :cl] = torch.arange(sl - 1, sl + cl - 1, device=device)
            teacher_positions[row, :cl] = torch.arange(tl - 1, tl + cl - 1, device=device)

        return {
            "student_input_ids": student_ids,
            "student_attention_mask": student_attention,
            "teacher_input_ids": teacher_ids,
            "teacher_attention_mask": teacher_attention,
            "sampled_token_ids": sampled_ids,
            "labels": completion_labels,
            "student_prediction_positions": student_positions,
            "teacher_prediction_positions": teacher_positions,
        }

    @staticmethod
    def _gather_prediction_logits(logits, positions):
        index = positions.unsqueeze(-1).expand(-1, -1, logits.shape[-1])
        return torch.gather(logits, dim=1, index=index)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute the self-distillation loss with memory-efficient log-prob extraction.

        Memory optimization: Extract only needed log-probs immediately and free large tensors.
        """
        packed = self._repack_for_loss(inputs)
        sampled_token_ids = packed["sampled_token_ids"]
        shifted_labels = packed["labels"]

        # === STUDENT FORWARD - Extract log-probs immediately ===
        outputs_student = model(
            input_ids=packed["student_input_ids"],
            attention_mask=packed["student_attention_mask"],
        )

        # Extract only what we need and convert to log-probs immediately
        student_logits = self._gather_prediction_logits(
            outputs_student.logits, packed["student_prediction_positions"]
        )

        if self.use_thinking_machines_loss:
            # For reverse KL, we only need log-probs of sampled tokens
            student_log_probs = F.log_softmax(student_logits / self.temperature, dim=-1)
            student_log_probs_sampled = torch.gather(
                student_log_probs, dim=-1, index=sampled_token_ids.unsqueeze(-1)
            ).squeeze(-1)
            del student_logits, student_log_probs  # Free immediately!
        else:
            # For JSD, keep logits (temperature will be applied in generalized_jsd_loss)
            student_logits_for_loss = student_logits
            del student_logits

        # Free the full outputs (but keep reference for return_outputs if needed)
        if return_outputs:
            # Create a minimal output object to return (just the loss, no logits)
            class MinimalOutput:
                def __init__(self):
                    self.loss = None

            minimal_output = MinimalOutput()

        del outputs_student
        empty_cache()

        # === TEACHER FORWARD - Extract log-probs immediately ===
        # Choose teacher context based on mode:
        #   use_ema_teacher  → swap in EMA weights temporarily
        #   fixed_teacher    → disable LoRA adapters (base model = initial policy)
        #   default (dynamic)→ no-op, use current student weights
        adapter_context = self._teacher_context(model)

        with torch.no_grad(), adapter_context:
            outputs_teacher = model(
                input_ids=packed["teacher_input_ids"],
                attention_mask=packed["teacher_attention_mask"],
            )

            teacher_logits = self._gather_prediction_logits(
                outputs_teacher.logits, packed["teacher_prediction_positions"]
            )

            if self.use_thinking_machines_loss:
                teacher_log_probs = F.log_softmax(teacher_logits / self.temperature, dim=-1)
                teacher_log_probs_sampled = torch.gather(
                    teacher_log_probs, dim=-1, index=sampled_token_ids.unsqueeze(-1)
                ).squeeze(-1)
                del teacher_logits, teacher_log_probs  # Free immediately!
            else:
                teacher_logits_for_loss = teacher_logits
                del teacher_logits

            del outputs_teacher
            empty_cache()

        # === COMPUTE LOSS with only small tensors ===
        if self.use_thinking_machines_loss:
            # Thinking Machines uses RL-style policy gradient:
            # Advantage = log π_teacher(x) - log π_student(x)
            # Loss = -E[Advantage * log π_student(x)]
            #
            # CRITICAL: advantage must be detached to prevent gradients flowing through it.
            # We want: ∇θ L = -E[A(x) * ∇θ log π_student(x)]
            # NOT: ∇θ L = -E[(T(x) - S(x)) * ∇θ S(x)] where both terms differentiate

            advantage = (teacher_log_probs_sampled - student_log_probs_sampled).detach()

            # Apply masking before computing loss
            if shifted_labels is not None:
                mask = shifted_labels != -100
                advantage = advantage[mask]
                student_log_probs_sampled_masked = student_log_probs_sampled[mask]
            else:
                student_log_probs_sampled_masked = student_log_probs_sampled

            # Policy gradient loss: -advantage * log π_student
            # Negative because we minimize loss (gradient descent), but want to maximize reward
            loss = -(advantage * student_log_probs_sampled_masked).mean()

            del (
                student_log_probs_sampled,
                teacher_log_probs_sampled,
                advantage,
                student_log_probs_sampled_masked,
            )
        else:
            # Temperature is applied inside generalized_jsd_loss
            loss = self.generalized_jsd_loss(
                student_logits=student_logits_for_loss,
                teacher_logits=teacher_logits_for_loss,
                labels=shifted_labels,
                beta=self.beta,
                temperature=self.temperature,  # Let the function handle temperature
                top_k=self.top_k_loss,
                token_clip=self.jsd_token_clip,
            )
            del student_logits_for_loss, teacher_logits_for_loss

        empty_cache()

        if return_outputs:
            minimal_output.loss = loss
            return (loss, minimal_output)
        else:
            return loss

    def generate_teacher_reasoning(
        self, model, teacher_reasoning_prompts, teacher_reasoning_attention_mask=None
    ):
        """Generate teacher's reasoning about the solution."""
        if self.use_vllm:
            # Use vLLM for fast reasoning generation
            return self._generate_teacher_reasoning_vllm(teacher_reasoning_prompts)
        else:
            # Use transformers generation (slower)
            with torch.no_grad():
                # Temporarily enable KV cache
                original_use_cache = model.config.use_cache
                original_gen_use_cache = self.reasoning_generation_config.use_cache

                model.config.use_cache = True
                self.reasoning_generation_config.use_cache = True

                # If fixed_teacher=True, disable LoRA adapters
                adapter_context = self._teacher_context(model)

                try:
                    with adapter_context:
                        reasoning_outputs = model.generate(
                            input_ids=teacher_reasoning_prompts,
                            attention_mask=teacher_reasoning_attention_mask,
                            generation_config=self.reasoning_generation_config,
                            return_dict_in_generate=True,
                            use_cache=True,
                        )
                        reasoning_ids = reasoning_outputs.sequences
                finally:
                    model.config.use_cache = original_use_cache
                    self.reasoning_generation_config.use_cache = original_gen_use_cache

                return reasoning_ids

    PROBLEM_BRIEF_SYSTEM_PROMPT = """Prepare a problem brief that helps another model solve the math problem. Use only the problem statement and reliable mathematical knowledge.

Include:
1. Target and structure: Identify what is asked, the key givens and constraints, and the main mathematical challenge.
2. Relevant principles: Explain the most useful principles, including their formulas, meaning, and applicability conditions. Connect them to specific features of this problem and explain how they help. Do not merely name theorems.
3. Suggested approach: Propose a useful setup and the main subgoals, explaining why they help. Local setup equations are allowed, but leave the calculations and proof to the solver. Allow other valid approaches.
4. Pitfalls and checks: Note problem-specific mistakes, conditions that still need verification, and how to check the result.

Prioritize explaining principles and their connection to the problem. Avoid repeating the statement, listing unrelated theory, or inventing assumptions. Do not give the final answer or a complete solution. Keep the brief focused and proportionate to the problem's difficulty, within 700 tokens.

Output only the brief.""" # 完整版本








    PROBLEM_BRIEF_TEACHER_CONNECTOR = (
        "Use the brief below to help solve the original problem correctly. "
        "Keep each step valid and check the current result before continuing.\n"
    )

    def _load_problem_brief_cache(self, path):
        if not path.is_file():
            return
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                problem = str(record.get("problem", ""))
                brief = str(record.get("problem_brief") or record.get("brief") or record.get("contract") or "")
                brief = brief.strip()
                if not problem or not brief:
                    raise ValueError(f"Invalid problem brief cache record at {path}:{line_number}")
                source = record.get("source", "base_model")
                if source != self.problem_brief_source:
                    continue
                if source == "deepseek" and (
                    record.get("source_model") != self.problem_brief_deepseek_model
                    or record.get("base_url") != self.problem_brief_deepseek_base_url
                ):
                    continue
                if source == "openai_compatible" and (
                    record.get("source_model") != self.problem_brief_external_model
                    or record.get("base_url") != self.problem_brief_external_base_url
                    or record.get("prompt") != self.PROBLEM_BRIEF_SYSTEM_PROMPT
                    or record.get("thinking") is not self.problem_brief_external_thinking
                    or len(self._brief_token_ids(brief)) > self.PROBLEM_BRIEF_OUTPUT_MAX_TOKENS
                ):
                    continue
                if source == "base_model" and (
                    (
                        not self.problem_brief_allow_source_model_mismatch
                        and record.get("source_model") != self.model_name_or_path
                    )
                    or record.get("source_checkpoint") != self._problem_brief_source_checkpoint
                    or record.get("prompt") != self.PROBLEM_BRIEF_SYSTEM_PROMPT
                    or (record.get("thinking") is not True and record.get("generation_strategy")
                        != self.PROBLEM_BRIEF_GENERATION_STRATEGY)
                    or len(self._brief_token_ids(brief)) > self.PROBLEM_BRIEF_OUTPUT_MAX_TOKENS
                ):
                    continue
                self._problem_brief_cache[problem] = brief

    def _append_problem_brief_cache(self, records):
        if self._problem_brief_cache_path is None or not records or not self.accelerator.is_main_process:
            return
        with self._problem_brief_cache_path.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        self._problem_brief_write_count += len(records)

    def _build_problem_brief_prompt(self, problem, thinking=True):
        return self.processing_class.apply_chat_template(
            [
                {"role": "system", "content": self.PROBLEM_BRIEF_SYSTEM_PROMPT},
                {"role": "user", "content": f"Problem:\n{problem}"},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )

    def _decode_prompt_rows(self, input_ids, attention_mask=None):
        texts = []
        for row in range(input_ids.shape[0]):
            ids = input_ids[row]
            if attention_mask is not None:
                ids = ids[attention_mask[row].bool()]
            texts.append(
                self.processing_class.decode(
                    ids,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            )
        return texts

    @staticmethod
    def _extract_problem_brief(text):
        # Qwen3's generation prompt opens <think>; completion includes </think>.
        # Never give the teacher raw reasoning or an unfinished solution.
        if "</think>" not in text:
            raise RuntimeError(
                "Problem brief generation did not finish thinking. Increase "
                "problem_brief_max_tokens (the budget includes thinking and the brief)."
            )
        brief = text.split("</think>", 1)[1].strip()
        if not brief:
            raise RuntimeError("Problem brief generation finished thinking but returned no brief.")
        return brief

    PROBLEM_BRIEF_OUTPUT_MAX_TOKENS = 1024
    PROBLEM_BRIEF_GENERATION_STRATEGY = "thinking_then_nonthinking_1024_v1"

    def _brief_token_ids(self, text):
        return self.processing_class.encode(text, add_special_tokens=False)

    def _cap_problem_brief(self, text):
        # Count the actual cached/teacher-side text, excluding the thinking trace.
        ids = self._brief_token_ids(text)
        while len(ids) > self.PROBLEM_BRIEF_OUTPUT_MAX_TOKENS:
            text = self.processing_class.decode(
                ids[:self.PROBLEM_BRIEF_OUTPUT_MAX_TOKENS],
                skip_special_tokens=True, clean_up_tokenization_spaces=False,
            ).strip()
            new_ids = self._brief_token_ids(text)
            if len(new_ids) >= len(ids):
                text = text[:-1]
                new_ids = self._brief_token_ids(text)
            ids = new_ids
        return text

    def _generate_problem_briefs_with_fallback(self, problems, generate):
        rows = generate(problems, True, self.problem_brief_max_tokens)
        # Every rank uses rank 0's outputs and retry subset, including TP/server mode.
        rows = broadcast_object_list(rows, from_process=0)
        briefs = [None] * len(problems)
        retry_indices = []
        for index, ids in enumerate(rows):
            text = self.processing_class.decode(ids, skip_special_tokens=True)
            try:
                brief = self._extract_problem_brief(text)
            except RuntimeError:
                brief = None
            if (len(ids) >= self.problem_brief_max_tokens or brief is None
                    or len(self._brief_token_ids(brief)) > self.PROBLEM_BRIEF_OUTPUT_MAX_TOKENS):
                retry_indices.append(index)
            else:
                briefs[index] = brief

        if retry_indices:
            print(f"Problem briefs: retrying {len(retry_indices)}/{len(problems)} "
                  "without thinking (output limit: 1024 tokens).", flush=True)
            retry_problems = [problems[index] for index in retry_indices]
            retry_rows = generate(retry_problems, False, self.PROBLEM_BRIEF_OUTPUT_MAX_TOKENS)
            retry_rows = broadcast_object_list(retry_rows, from_process=0)
            for index, ids in zip(retry_indices, retry_rows, strict=True):
                text = self.processing_class.decode(ids, skip_special_tokens=True).strip()
                # Some models still emit an empty thinking block in nonthinking mode.
                if "</think>" in text:
                    text = text.split("</think>", 1)[1].strip()
                elif "<think>" in text:
                    raise RuntimeError("Nonthinking retry returned unfinished thinking instead of a brief.")
                brief = self._cap_problem_brief(text)
                if not brief:
                    raise RuntimeError("Nonthinking retry returned an empty problem brief.")
                if len(ids) >= self.PROBLEM_BRIEF_OUTPUT_MAX_TOKENS:
                    print("Problem brief nonthinking retry reached the 1024-token cap; "
                          "keeping the bounded output.", flush=True)
                briefs[index] = brief
        self._problem_brief_thinking_used = {
            problem: index not in retry_indices for index, problem in enumerate(problems)
        }
        return briefs

    def _generate_problem_briefs_vllm(self, problems):
        try:
            return self._generate_problem_briefs_with_fallback(
                problems, self._generate_problem_brief_ids_vllm,
            )
        finally:
            # Keep the engine awake for the nonthinking retry.
            if (
                self.vllm_mode == "colocate"
                and self.vllm_enable_sleep_mode
                and not self._problem_brief_generate_from_current_policy
            ):
                self.vllm_engine.sleep(level=2)

    def _generate_problem_briefs_transformers(self, model, problems):
        return self._generate_problem_briefs_with_fallback(
            problems, lambda batch, thinking, max_tokens: self._generate_problem_brief_ids_transformers(
                model, batch, thinking, max_tokens,
            ),
        )

    def _generate_problem_brief_ids_vllm(self, problems, thinking, max_tokens):
        prompts = [self._build_problem_brief_prompt(problem, thinking=thinking) for problem in problems]
        top_k = self.problem_brief_top_k if self.problem_brief_top_k and self.problem_brief_top_k > 0 else -1
        sampling_params = SamplingParams(
            n=1,
            temperature=self.problem_brief_temperature,
            top_p=self.problem_brief_top_p,
            top_k=top_k,
            max_tokens=max_tokens,
        )

        if self.vllm_mode == "server":
            all_prompts = gather_object(prompts)
            if self.accelerator.is_main_process:
                completion_ids = self.vllm_client.generate(
                    prompts=all_prompts,
                    n=1,
                    temperature=self.problem_brief_temperature,
                    top_p=self.problem_brief_top_p,
                    top_k=top_k,
                    max_tokens=max_tokens,
                )
            else:
                completion_ids = [None] * len(all_prompts)
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts),
                (self.accelerator.process_index + 1) * len(prompts),
            )
            completion_ids = completion_ids[process_slice]
        elif self.vllm_mode == "colocate" and self.vllm_tensor_parallel_size == 1:
            # _ensure_problem_briefs supplies the same global list on every rank.
            # Give each independent engine distinct requests, then restore order.
            indices = list(range(self.accelerator.process_index, len(prompts),
                                 self.accelerator.num_processes))
            local_prompts = [prompts[index] for index in indices]
            payload = {"rows": [], "error": None}
            try:
                if local_prompts:
                    outputs = self.vllm_engine.generate(
                        local_prompts, sampling_params=sampling_params, use_tqdm=False,
                    )
                    payload["rows"] = [
                        (index, list(output.outputs[0].token_ids))
                        for index, output in zip(indices, outputs, strict=True)
                    ]
            except Exception as exc:
                payload["error"] = f"rank {self.accelerator.process_index}: {type(exc).__name__}: {exc}"
            # Empty shards still participate, including retries smaller than GPU count.
            payloads = gather_object([payload])
            errors = [item["error"] for item in payloads if item["error"]]
            if errors:
                raise RuntimeError("Distributed brief generation failed: " + "; ".join(errors))
            indexed_rows = [row for item in payloads for row in item["rows"]]
            indexed_rows.sort(key=lambda row: row[0])
            if [index for index, _ in indexed_rows] != list(range(len(prompts))):
                raise RuntimeError("Distributed brief generation returned missing or duplicate results.")
            completion_ids = [ids for _, ids in indexed_rows]
        elif self.vllm_mode == "colocate":
            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                orig_size = len(prompts)
                gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                torch.distributed.all_gather_object(gathered_prompts, prompts, group=self.vllm_tp_group)
                all_prompts = [prompt for sublist in gathered_prompts for prompt in sublist]
            else:
                all_prompts = prompts
            all_outputs = self.vllm_engine.generate(
                all_prompts,
                sampling_params=sampling_params,
                use_tqdm=False,
            )
            completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]
            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                local_rank_in_group = torch.distributed.get_rank(group=self.vllm_tp_group)
                tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                completion_ids = completion_ids[tp_slice]
        else:
            raise ValueError(f"Unknown vllm_mode: {self.vllm_mode}")

        return completion_ids

    def _teacher_context(self, model):
        if self.use_ema_teacher:
            return self._ema_teacher_context(model)
        unwrapped = self.accelerator.unwrap_model(model)
        if self.fixed_teacher and is_peft_model(unwrapped):
            return unwrapped.disable_adapter()
        return nullcontext()

    def _generate_problem_brief_ids_transformers(self, model, problems, thinking, max_tokens):
        prompts = [self._build_problem_brief_prompt(problem, thinking=thinking) for problem in problems]
        encoded = self.processing_class(
            prompts,
            padding="longest",
            truncation=True,
            max_length=self.args.max_length,
            return_tensors="pt",
        ).to(self.accelerator.device)
        do_sample = self.problem_brief_temperature > 0
        config_kwargs = {
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.processing_class.pad_token_id,
            "use_cache": True,
        }
        if do_sample:
            config_kwargs["temperature"] = self.problem_brief_temperature
            config_kwargs["top_p"] = self.problem_brief_top_p
            if self.problem_brief_top_k is not None and self.problem_brief_top_k > 0:
                config_kwargs["top_k"] = self.problem_brief_top_k
        config = GenerationConfig(**config_kwargs)
        eos_token_id = getattr(self.model.generation_config, "eos_token_id", None)
        if eos_token_id is not None:
            config.eos_token_id = eos_token_id
        original_use_cache = model.config.use_cache
        model.config.use_cache = True
        brief_model_context = (
            nullcontext()
            if self._problem_brief_generate_from_current_policy
            else self._teacher_context(model)
        )
        try:
            with torch.no_grad(), brief_model_context:
                outputs = model.generate(
                    input_ids=encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                    generation_config=config,
                    return_dict_in_generate=True,
                    use_cache=True,
                )
        finally:
            model.config.use_cache = original_use_cache
        prompt_width = encoded["input_ids"].shape[1]
        completion_ids = []
        eos_ids = set([eos_token_id] if isinstance(eos_token_id, int) else (eos_token_id or []))
        for row in outputs.sequences:
            ids = row[prompt_width:].tolist()
            # Remove batch padding after the first EOS before checking the budget.
            for index, token in enumerate(ids):
                if token in eos_ids:
                    ids = ids[:index + 1]
                    break
            completion_ids.append(ids)
        return completion_ids

    def _ensure_problem_briefs_deepseek(self, problems):
        # Every rank participates even when its own problems are already cached.
        missing = [p for p in dict.fromkeys(problems) if p not in self._problem_brief_cache]
        missing = list(dict.fromkeys(gather_object(missing)))
        if missing:
            payload = [None]
            if self.accelerator.is_main_process:
                try:
                    if self._problem_brief_deepseek_client is None:
                        api_key = os.environ.get("DEEPSEEK_API_KEY")
                        if not api_key:
                            raise ValueError("Set DEEPSEEK_API_KEY in the launch environment")
                        from openai import OpenAI

                        self._problem_brief_deepseek_client = OpenAI(
                            api_key=api_key,
                            base_url=self.problem_brief_deepseek_base_url,
                            timeout=60.0,
                            max_retries=2,
                        )
                    def generate_one(problem):
                        response = self._problem_brief_deepseek_client.chat.completions.create(
                            model=self.problem_brief_deepseek_model,
                            messages=[
                                {"role": "system", "content": self.PROBLEM_BRIEF_SYSTEM_PROMPT},
                                {"role": "user", "content": f"Problem:\n{problem}"},
                            ],
                            max_tokens=self.problem_brief_max_tokens,
                            temperature=self.problem_brief_temperature,
                            top_p=self.problem_brief_top_p,
                        )
                        message = response.choices[0].message
                        # Some DeepSeek-compatible gateways put the visible answer in
                        # reasoning_content. Accept it as a fallback instead of turning a
                        # successful response into the opaque "ValueError" below.
                        brief = (message.content or getattr(message, "reasoning_content", "") or "").strip()
                        if not brief:
                            raise ValueError("DeepSeek returned an empty problem brief")
                        return {
                            "problem": problem,
                            "problem_brief": brief,
                            "prompt": self.PROBLEM_BRIEF_SYSTEM_PROMPT,
                            "source": "deepseek",
                            "source_model": self.problem_brief_deepseek_model,
                            "base_url": self.problem_brief_deepseek_base_url,
                        }

                    records = []
                    # Requests are concurrent, while cache writes remain in this main
                    # thread. Each completed request is persisted immediately so Ctrl-C
                    # leaves a usable cache for the next run.
                    with ThreadPoolExecutor(max_workers=self.problem_brief_deepseek_concurrency) as executor:
                        futures = {executor.submit(generate_one, problem): problem for problem in missing}
                        for future in as_completed(futures):
                            record = future.result()
                            self._append_problem_brief_cache([record])
                            self._problem_brief_cache[record["problem"]] = record["problem_brief"]
                            records.append(record)
                    payload[0] = {"records": records}
                except Exception as exc:
                    # Propagate failure to every rank without logging credentials or responses.
                    detail = str(exc)
                    key = os.environ.get("DEEPSEEK_API_KEY")
                    if key:
                        detail = detail.replace(key, "<redacted>")
                    payload[0] = {"error": type(exc).__name__,
                                  "status_code": getattr(exc, "status_code", None),
                                  "detail": detail[:500]}
            payload = broadcast_object_list(payload, from_process=0)
            result = payload[0]
            if "error" in result:
                raise RuntimeError(
                    f"DeepSeek problem brief generation failed: {result['error']} "
                    f"(HTTP {result['status_code']}): {result.get('detail', '')}. "
                    "Check DEEPSEEK_API_KEY, the openai package, endpoint and model availability."
                )
            for record in result["records"]:
                self._problem_brief_cache[record["problem"]] = record["problem_brief"]
        return [self._problem_brief_cache[p] for p in problems]

    def _ensure_problem_briefs_openai_compatible(self, problems):
        """Generate briefs through any OpenAI-compatible chat-completions server."""
        missing = [p for p in dict.fromkeys(problems) if p not in self._problem_brief_cache]
        missing = list(dict.fromkeys(gather_object(missing)))
        if missing:
            payload = [None]
            if self.accelerator.is_main_process:
                api_key = None
                try:
                    api_key = self.problem_brief_external_api_key or os.environ.get("PROBLEM_BRIEF_API_KEY")
                    if not api_key:
                        raise ValueError(
                            "Set problem_brief_external_api_key or PROBLEM_BRIEF_API_KEY "
                            "for the OpenAI-compatible problem-brief server"
                        )
                    if self._problem_brief_external_client is None:
                        from openai import OpenAI

                        self._problem_brief_external_client = OpenAI(
                            api_key=api_key,
                            base_url=self.problem_brief_external_base_url,
                            timeout=120.0,
                            max_retries=2,
                        )

                    def generate_one(problem):
                        request = {
                            "model": self.problem_brief_external_model,
                            "messages": [
                                {"role": "system", "content": self.PROBLEM_BRIEF_SYSTEM_PROMPT},
                                {"role": "user", "content": f"Problem:\n{problem}"},
                            ],
                            "max_tokens": self.problem_brief_max_tokens,
                            "temperature": self.problem_brief_temperature,
                            "top_p": self.problem_brief_top_p,
                        }
                        if self.problem_brief_external_thinking:
                            # vLLM's OpenAI-compatible server accepts this Qwen chat-template
                            # option. Gate it so the same source also works with other servers.
                            request["extra_body"] = {
                                "chat_template_kwargs": {"enable_thinking": True}
                            }
                        response = self._problem_brief_external_client.chat.completions.create(**request)
                        if not response.choices:
                            raise ValueError("OpenAI-compatible server returned no choices")
                        message = response.choices[0].message
                        content = (getattr(message, "content", None) or "").strip()
                        reasoning = (getattr(message, "reasoning_content", None) or "").strip()
                        brief = content or reasoning
                        if "</think>" in brief:
                            brief = brief.split("</think>", 1)[1].strip()
                        if "<think>" in brief:
                            raise ValueError("OpenAI-compatible server returned unfinished thinking content")
                        brief = self._cap_problem_brief(brief)
                        if not brief:
                            raise ValueError("OpenAI-compatible server returned an empty problem brief")
                        return {
                            "problem": problem,
                            "problem_brief": brief,
                            "prompt": self.PROBLEM_BRIEF_SYSTEM_PROMPT,
                            "source": "openai_compatible",
                            "source_model": self.problem_brief_external_model,
                            "base_url": self.problem_brief_external_base_url,
                            "thinking": self.problem_brief_external_thinking,
                        }

                    records = []
                    with ThreadPoolExecutor(max_workers=self.problem_brief_external_concurrency) as executor:
                        futures = {executor.submit(generate_one, problem): problem for problem in missing}
                        for future in as_completed(futures):
                            record = future.result()
                            self._append_problem_brief_cache([record])
                            self._problem_brief_cache[record["problem"]] = record["problem_brief"]
                            records.append(record)
                    payload[0] = {"records": records}
                except Exception as exc:
                    detail = str(exc)
                    if api_key:
                        detail = detail.replace(api_key, "<redacted>")
                    payload[0] = {
                        "error": type(exc).__name__,
                        "status_code": getattr(exc, "status_code", None),
                        "detail": detail[:500],
                    }
            payload = broadcast_object_list(payload, from_process=0)
            result = payload[0]
            if "error" in result:
                raise RuntimeError(
                    f"OpenAI-compatible problem brief generation failed: {result['error']} "
                    f"(HTTP {result['status_code']}): {result.get('detail', '')}. "
                    "Check the server URL, model name, API key, and openai package."
                )
            for record in result["records"]:
                self._problem_brief_cache[record["problem"]] = record["problem_brief"]
        return [self._problem_brief_cache[p] for p in problems]

    def _ensure_problem_briefs(self, model, problems):
        if self.problem_brief_source == "deepseek":
            return self._ensure_problem_briefs_deepseek(problems)
        if self.problem_brief_source == "openai_compatible":
            return self._ensure_problem_briefs_openai_compatible(problems)
        all_problems = gather_object(list(problems))
        missing = [problem for problem in dict.fromkeys(all_problems) if problem not in self._problem_brief_cache]
        if missing:
            if self.use_vllm:
                # Preflight uses the initial local vLLM weights. Later cache misses
                # must also use the fixed base teacher, not the synced LoRA policy.
                restore_student = (
                    self.fixed_teacher
                    and self.state.global_step > 0
                    and not self._problem_brief_generate_from_current_policy
                )
                if restore_student:
                    self._move_model_to_vllm(base_model_only=True)
                try:
                    self._wake_vllm_if_needed()
                    briefs = self._generate_problem_briefs_vllm(missing)
                finally:
                    if restore_student:
                        self._move_model_to_vllm()
            else:
                briefs = self._generate_problem_briefs_transformers(model, missing)
            # All ranks requested the same batch. Share one canonical result so
            # teacher guidance and the main-process cache agree across ranks.
            briefs = broadcast_object_list(briefs, from_process=0)
            records = []
            for problem, brief in zip(missing, briefs, strict=True):
                brief = brief.strip()
                if not brief:
                    raise RuntimeError(f"Base model generated an empty problem brief for: {problem}")
                self._problem_brief_cache[problem] = brief
                records.append(
                    {
                        "problem": problem,
                        "problem_brief": brief,
                        "prompt": self.PROBLEM_BRIEF_SYSTEM_PROMPT,
                        "source_model": self.model_name_or_path,
                        "source": "base_model",
                        "source_checkpoint": self._problem_brief_source_checkpoint,
                        "thinking": getattr(self, "_problem_brief_thinking_used", {}).get(problem, True),
                        "generation_strategy": self.PROBLEM_BRIEF_GENERATION_STRATEGY,
                    }
                )
            self._append_problem_brief_cache(records)
            print(f"Generated and cached {len(records)} missing problem briefs.")
        return [self._problem_brief_cache[problem] for problem in problems]

    def configure_problem_brief_refresh(
        self,
        dataset,
        max_examples=None,
        batch_size=None,
        examples_per_step=None,
    ):
        """Remember the precompute scope used after each checkpoint save."""
        self._problem_brief_refresh_dataset = dataset
        self._problem_brief_refresh_max_examples = max_examples
        self._problem_brief_refresh_batch_size = batch_size
        self._problem_brief_examples_per_step = examples_per_step
        if self.refresh_problem_briefs_on_save and (
            examples_per_step is None or int(examples_per_step) <= 0
        ):
            raise ValueError("Checkpoint brief refresh requires a positive examples_per_step.")

    def refresh_problem_briefs_from_checkpoint(self, checkpoint_step):
        """Replace the active cache with briefs generated by the saved policy step."""
        if not self.refresh_problem_briefs_on_save:
            return
        checkpoint_step = int(checkpoint_step)
        if checkpoint_step <= 0 or checkpoint_step == self._last_problem_brief_refresh_step:
            return
        if self._problem_brief_refresh_dataset is None:
            raise RuntimeError("Problem brief checkpoint refresh was not configured with a dataset.")

        max_steps = int(self.args.max_steps)
        if max_steps > 0 and checkpoint_step >= max_steps:
            self._last_problem_brief_refresh_step = checkpoint_step
            if self.accelerator.is_main_process:
                print(
                    f"Skipping problem brief refresh at checkpoint-{checkpoint_step}: training is complete.",
                    flush=True,
                )
            return

        self.accelerator.wait_for_everyone()
        checkpoint_path = Path(self.args.output_dir) / f"checkpoint-{checkpoint_step}"
        if not checkpoint_path.is_dir():
            raise RuntimeError(f"Saved checkpoint not found before brief refresh: {checkpoint_path}")
        cache_path = self._problem_brief_refresh_cache_dir / f"checkpoint-{checkpoint_step}.jsonl"
        self._problem_brief_refresh_cache_dir.mkdir(parents=True, exist_ok=True)
        self._problem_brief_cache_path = cache_path
        self._problem_brief_source_checkpoint = checkpoint_step
        self._problem_brief_cache = {}
        self._problem_brief_write_count = 0
        self._load_problem_brief_cache(cache_path)

        if self.accelerator.is_main_process:
            print(
                f"Refreshing problem briefs from {checkpoint_path}; "
                f"loaded {len(self._problem_brief_cache)} cached briefs from {cache_path}.",
                flush=True,
            )

        # The in-memory policy is exactly the checkpoint that was just saved.
        # Sync it once to vLLM, then keep those weights fixed throughout refresh.
        if self.use_vllm:
            self._move_model_to_vllm()
            self._last_vllm_sync_step = checkpoint_step

        self._problem_brief_generate_from_current_policy = True
        try:
            start_index = checkpoint_step * int(self._problem_brief_examples_per_step)
            self.prepare_problem_briefs_for_dataset(
                self._problem_brief_refresh_dataset,
                max_examples=self._problem_brief_refresh_max_examples,
                batch_size=self._problem_brief_refresh_batch_size,
                start_index=start_index,
            )
        finally:
            self._problem_brief_generate_from_current_policy = False

        self._last_problem_brief_refresh_step = checkpoint_step
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            print(
                f"Problem brief refresh from checkpoint-{checkpoint_step} completed: {cache_path}",
                flush=True,
            )

    def prepare_problem_briefs_for_dataset(
        self,
        dataset,
        max_examples=None,
        batch_size=None,
        start_index=0,
    ):
        if not self.use_problem_brief:
            return
        start_index = int(start_index)
        if start_index < 0:
            raise ValueError("problem brief precompute start_index must be nonnegative")
        if max_examples is None or max_examples <= 0:
            max_examples = len(dataset) - start_index
        end_index = min(start_index + int(max_examples), len(dataset))
        batch_size = int(batch_size if batch_size is not None else self.args.per_device_train_batch_size)
        if batch_size < 1:
            raise ValueError("problem_brief_batch_size must be positive")

        problems = []
        seen = set()
        for index in range(start_index, end_index):
            problem = str(dataset[index]["problem"])
            if problem in seen:
                continue
            seen.add(problem)
            problems.append(problem)

        missing = [problem for problem in problems if problem not in self._problem_brief_cache]
        print(
            f"Problem brief preflight dataset[{start_index}:{end_index}]: "
            f"{len(problems)} unique problems, "
            f"{len(problems) - len(missing)} cached, {len(missing)} missing."
        )
        if self.problem_brief_source == "deepseek":
            deepseek_batch_size = max(batch_size, self.problem_brief_deepseek_concurrency)
            for start in range(0, len(problems), deepseek_batch_size):
                self._ensure_problem_briefs_deepseek(problems[start : start + deepseek_batch_size])
                if self.accelerator.is_main_process:
                    print(
                        f"DeepSeek brief preflight: "
                        f"{min(start + deepseek_batch_size, len(problems))}/{len(problems)} problems ready."
                    )
            return
        if not missing:
            return

        with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
            for start in range(0, len(missing), batch_size):
                chunk = missing[start : start + batch_size]
                self._ensure_problem_briefs(unwrapped_model, chunk)
                done = min(start + batch_size, len(missing))
                print(f"Problem brief preflight generated {done}/{len(missing)} missing briefs.")

    def _build_brief_teacher_prompts(self, problems, briefs, device):
        prompt_texts = []
        for problem, brief in zip(problems, briefs, strict=True):
            user_content = (
                f"Problem: {problem}\n\n"
                f"{self.PROBLEM_BRIEF_TEACHER_CONNECTOR}\n"
                f"=== Problem Brief ===\n{brief.strip()}\n=== End Problem Brief ===\n\n"
                "Please reason step by step, and put your final answer within \\boxed{}."
            )
            prompt_texts.append(
                self.processing_class.apply_chat_template(
                    [{"role": "user", "content": user_content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.teacher_thinking,
                )
            )
        no_pad = self.processing_class(
            prompt_texts,
            padding=False,
            truncation=True,
            max_length=self.args.max_length,
        )
        lengths = [len(ids) for ids in no_pad["input_ids"]]
        max_len = max(lengths)
        encoded = self.processing_class(
            prompt_texts,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        return {
            "teacher_prompts": encoded["input_ids"].to(device),
            "teacher_prompt_attention_mask": encoded["attention_mask"].to(device),
            "teacher_prompt_length": max_len,
            "teacher_prompt_lengths_per_example": torch.tensor(lengths, device=device),
        }

    def _save_problem_brief_intermediates(self, inputs, briefs, prompt_texts, completion_texts, loss):
        if not self.save_problem_brief_intermediates or not self.accelerator.is_main_process:
            return
        output_path = Path(self.args.output_dir) / "problem_brief_intermediates.jsonl"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("a", encoding="utf-8") as handle:
            for problem, brief, prompt, completion in zip(
                inputs["problems"], briefs, prompt_texts, completion_texts, strict=True
            ):
                handle.write(
                    json.dumps(
                        {
                            "step": int(self.state.global_step),
                            "loss": float(loss.detach().cpu()),
                            "problem": problem,
                            "problem_brief": brief,
                            "student_prompt": prompt,
                            "student_rollout": completion,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    def generate_on_policy_outputs(self, model, inputs, generation_config, pad_token_id=None):
        """Generate on-policy outputs from student prompts only."""
        import time

        start_time = time.time()

        # Temporarily enable KV cache for generation if it was disabled for training
        original_use_cache = model.config.use_cache
        original_gen_use_cache = generation_config.use_cache

        model.config.use_cache = True
        generation_config.use_cache = True

        print(f"\n{'='*80}")
        print(f"GENERATION DEBUG INFO:")
        print(f"  Model dtype: {model.dtype}")
        print(f"  Model config use_cache: {model.config.use_cache}")
        print(f"  Attention implementation: {getattr(model.config, '_attn_implementation', 'unknown')}")
        print(f"  Generation config use_cache: {generation_config.use_cache}")
        print(f"  Batch size: {inputs['student_prompts'].shape[0]}")
        print(f"  Prompt length: {inputs['student_prompts'].shape[1]}")
        print(f"  Max new tokens: {generation_config.max_new_tokens}")
        print(f"{'='*80}\n")

        # Generate output with respect to the student prompt only
        try:
            generated_outputs = model.generate(
                input_ids=inputs["student_prompts"],
                attention_mask=inputs.get("student_prompt_attention_mask", None),
                generation_config=generation_config,
                return_dict_in_generate=True,
                use_cache=True,
            )
            # Get the generated token IDs
            generated_tokens = generated_outputs.sequences
        finally:
            # Restore original settings
            model.config.use_cache = original_use_cache
            generation_config.use_cache = original_gen_use_cache

        elapsed_time = time.time() - start_time
        num_prompts = generated_tokens.shape[0]
        total_completion_tokens = generated_tokens.shape[1] - inputs["student_prompts"].shape[1]
        num_tokens = total_completion_tokens * num_prompts
        avg_completion_length = total_completion_tokens
        tokens_per_sec = num_tokens / elapsed_time if elapsed_time > 0 else 0
        print(
            f"generation done - elapsed time: {elapsed_time:.2f}s, prompts: {num_prompts}, total tokens: {num_tokens}, avg length: {avg_completion_length}, speed: {tokens_per_sec:.1f} tok/s"
        )

        prompt_width = inputs["student_prompts"].shape[1]
        completion_tokens = generated_tokens[:, prompt_width:]
        completion_attention_mask = torch.ones_like(completion_tokens)
        eos_token_id = generation_config.eos_token_id
        if eos_token_id is not None:
            eos_ids = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)
            is_eos = torch.zeros_like(completion_tokens, dtype=torch.bool)
            for eos_id in eos_ids:
                is_eos |= completion_tokens.eq(eos_id)
            # Keep the first EOS as a valid generated token and mask everything after it.
            completion_attention_mask = torch.cat(
                [
                    torch.ones_like(is_eos[:, :1], dtype=torch.long),
                    (~is_eos[:, :-1]).cumprod(dim=1).long(),
                ],
                dim=1,
            )

        new_attention_mask = torch.cat(
            [inputs["student_prompt_attention_mask"], completion_attention_mask], dim=1
        )
        new_labels = generated_tokens.clone()

        if pad_token_id is not None:
            new_labels[new_attention_mask == 0] = -100

        return generated_tokens, new_attention_mask, new_labels

    @profiling_decorator
    def _generate_on_policy_outputs_vllm(self, inputs, generation_config, pad_token_id=None):
        """Generate on-policy outputs from student prompts using vLLM."""
        import time

        device = self.accelerator.device

        prompts_text_for_vllm = self.processing_class.batch_decode(
            inputs["student_prompts"],
            skip_special_tokens=False,
        )
        # Remove padding token text if it appears, as vLLM expects clean prompts
        if self.processing_class.pad_token:
            prompts_text_for_vllm = [
                p.replace(self.processing_class.pad_token, "") for p in prompts_text_for_vllm
            ]

        # Also decode prompts WITH special tokens for logging
        prompts_text_with_special = self.processing_class.batch_decode(
            inputs["student_prompts"],
            skip_special_tokens=False,
        )

        # system_prompt = "Please reason step by step, and put your final answer within \\boxed{}."
        # target_system_prompt = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
        # prompts_text = [p.replace(target_system_prompt, system_prompt) for p in prompts_text]
        # Add system prompt to prompts

        max_completion_length = generation_config.max_new_tokens
        temperature = generation_config.temperature
        # vLLM uses top_k=-1 for no top_k, transformers uses 0 or None.
        top_k = generation_config.top_k if generation_config.top_k and generation_config.top_k > 0 else -1
        # top_p, repetition_penalty, min_p, presence_penalty are not directly in generation_config, get from trainer args
        top_p = self.args.top_p if hasattr(self.args, "top_p") else 1.0
        repetition_penalty = self.args.repetition_penalty if hasattr(self.args, "repetition_penalty") else 1.0
        min_p = self.args.min_p if hasattr(self.args, "min_p") else 0.0
        presence_penalty = self.args.presence_penalty if hasattr(self.args, "presence_penalty") else 0.0

        # Start timing for vLLM generation
        start_time = time.time()

        if self.vllm_mode == "server":
            all_prompts_text = gather_object(prompts_text_for_vllm)
            if self.accelerator.is_main_process:
                completion_ids = self.vllm_client.generate(
                    prompts=all_prompts_text,
                    n=1,  # In GKD, we generate 1 completion per prompt from student
                    repetition_penalty=repetition_penalty,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    max_tokens=max_completion_length,
                    presence_penalty=presence_penalty,
                    guided_decoding_regex=self.vllm_guided_decoding_regex,
                )
            else:
                completion_ids = [None] * len(all_prompts_text)
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts_text_for_vllm),
                (self.accelerator.process_index + 1) * len(prompts_text_for_vllm),
            )
            completion_ids = completion_ids[process_slice]
        elif self.vllm_mode == "colocate":
            if self.vllm_guided_decoding_regex:
                guided_decoding = GuidedDecodingParams(
                    backend="outlines", regex=self.vllm_guided_decoding_regex
                )
            else:
                guided_decoding = None
            sampling_params = SamplingParams(
                n=1,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                max_tokens=max_completion_length,
                presence_penalty=presence_penalty,
                guided_decoding=guided_decoding,
            )

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                # Gather prompts from all ranks in the TP group and flatten.
                # Each rank starts with its own prompts; after gathering, all ranks see the full group set.
                orig_size = len(prompts_text_for_vllm)
                gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                torch.distributed.all_gather_object(
                    gathered_prompts, prompts_text_for_vllm, group=self.vllm_tp_group
                )
                all_prompts_text = [p for sublist in gathered_prompts for p in sublist]
            else:
                all_prompts_text = prompts_text_for_vllm

            all_outputs = self.vllm_engine.generate(
                all_prompts_text, sampling_params=sampling_params, use_tqdm=False
            )
            completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                # Slice completions for this rank within its TP group.
                # Each rank generates all outputs — we keep only our share.
                local_rank_in_group = torch.distributed.get_rank(group=self.vllm_tp_group)
                tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                completion_ids = completion_ids[tp_slice]

            if self.vllm_enable_sleep_mode:
                self.vllm_engine.sleep(level=2)
        else:
            raise ValueError(f"Unknown vllm_mode: {self.vllm_mode}")

        # Calculate and print vLLM generation statistics
        elapsed_time = time.time() - start_time
        total_completion_tokens = sum(len(ids) for ids in completion_ids)
        num_prompts = len(completion_ids)
        avg_completion_length = total_completion_tokens / num_prompts if num_prompts > 0 else 0
        tokens_per_sec = total_completion_tokens / elapsed_time if elapsed_time > 0 else 0
        print(
            f"vLLM generation done - elapsed time: {elapsed_time:.2f}s, prompts: {num_prompts}, total tokens: {total_completion_tokens}, avg length: {avg_completion_length:.1f}, speed: {tokens_per_sec:.1f} tok/s"
        )

        # We need to combine prompt and completion for new_input_ids
        # Tokenize prompts again to get prompt_ids on the correct device and format
        # Use prompts_text_for_vllm (without special tokens) for tokenization since vLLM expects clean text
        # Ensure add_special_tokens=False as vLLM typically handles prompts as raw text
        # Calculate max_length for prompts, ensuring it's positive
        prompt_max_length = (
            max(1, self.args.max_length - max_completion_length) if self.args.max_length else None
        )
        prompt_tokenized = self.processing_class(
            prompts_text_for_vllm,
            return_tensors="pt",
            padding="longest",
            truncation=True if prompt_max_length else False,
            max_length=prompt_max_length,
            add_special_tokens=False,
        ).to(device)
        prompt_ids = prompt_tokenized.input_ids

        completion_ids_tensors = [torch.tensor(ids, device=device) for ids in completion_ids]
        # Manually pad/truncate completions to max_completion_length length before using pad function
        padded_completion_ids_list = []
        for completion_tensor in completion_ids_tensors:
            if len(completion_tensor) > max_completion_length:
                # Truncate if longer than max_completion_length
                padded_completion_ids_list.append(completion_tensor[:max_completion_length])
            elif len(completion_tensor) < max_completion_length:
                # Pad if shorter than max_completion_length
                padding_needed = max_completion_length - len(completion_tensor)
                padded_tensor = torch.cat(
                    [
                        completion_tensor,
                        torch.full(
                            (padding_needed,), pad_token_id, device=device, dtype=completion_tensor.dtype
                        ),
                    ]
                )
                padded_completion_ids_list.append(padded_tensor)
            else:
                # Already the right length
                padded_completion_ids_list.append(completion_tensor)

        # Now all tensors are the same length, so we can stack them
        padded_completion_ids = torch.stack(padded_completion_ids_list)

        # Ensure prompt_ids and padded_completion_ids are 2D
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        if padded_completion_ids.ndim == 1:
            padded_completion_ids = padded_completion_ids.unsqueeze(0)

        new_input_ids = torch.cat([prompt_ids, padded_completion_ids], dim=1)

        completion_attention_mask = torch.zeros_like(padded_completion_ids, device=device)
        for row, ids in enumerate(completion_ids):
            completion_attention_mask[row, : min(len(ids), max_completion_length)] = 1
        new_attention_mask = torch.cat(
            [prompt_tokenized.attention_mask, completion_attention_mask], dim=1
        )
        new_labels = new_input_ids.clone()

        if pad_token_id is not None:
            new_labels[new_attention_mask == 0] = -100

        # Extract completion texts from the generated completion IDs
        completion_texts = []
        for comp_ids in completion_ids:
            completion_text = self.processing_class.decode(comp_ids, skip_special_tokens=False)
            completion_texts.append(completion_text)

        return new_input_ids, new_attention_mask, new_labels, prompts_text_with_special, completion_texts

    def _generate_teacher_reasoning_vllm(
        self, teacher_reasoning_prompts, teacher_reasoning_attention_mask=None
    ):
        """Generate teacher's reasoning using vLLM."""
        import time

        device = self.accelerator.device

        # Decode prompts for vLLM
        prompts_text = self.processing_class.batch_decode(
            teacher_reasoning_prompts,
            # Preserve the chat template and assistant-generation marker. Removing
            # special tokens turns reason_first into continuation of bare text
            # rather than a Qwen assistant thinking response.
            skip_special_tokens=False,
        )
        if self.processing_class.pad_token:
            prompts_text = [p.replace(self.processing_class.pad_token, "") for p in prompts_text]

        max_reasoning_length = self.reasoning_generation_config.max_new_tokens
        temperature = self.reasoning_generation_config.temperature
        top_k = (
            self.reasoning_generation_config.top_k
            if self.reasoning_generation_config.top_k and self.reasoning_generation_config.top_k > 0
            else -1
        )
        top_p = self.args.top_p if hasattr(self.args, "top_p") else 1.0

        start_time = time.time()

        if self.vllm_mode == "server":
            all_prompts_text = gather_object(prompts_text)
            if self.accelerator.is_main_process:
                completion_ids = self.vllm_client.generate(
                    prompts=all_prompts_text,
                    n=1,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    max_tokens=max_reasoning_length,
                )
            else:
                completion_ids = [None] * len(all_prompts_text)
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts_text),
                (self.accelerator.process_index + 1) * len(prompts_text),
            )
            completion_ids = completion_ids[process_slice]

        elif self.vllm_mode == "colocate":
            sampling_params = SamplingParams(
                n=1,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_tokens=max_reasoning_length,
            )

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                orig_size = len(prompts_text)
                gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                torch.distributed.all_gather_object(gathered_prompts, prompts_text, group=self.vllm_tp_group)
                all_prompts_text = [p for sublist in gathered_prompts for p in sublist]
            else:
                all_prompts_text = prompts_text

            all_outputs = self.vllm_engine.generate(
                all_prompts_text, sampling_params=sampling_params, use_tqdm=False
            )
            completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                local_rank_in_group = torch.distributed.get_rank(group=self.vllm_tp_group)
                tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                completion_ids = completion_ids[tp_slice]

            if self.vllm_enable_sleep_mode:
                self.vllm_engine.sleep(level=2)

        elapsed_time = time.time() - start_time
        total_tokens = sum(len(ids) for ids in completion_ids)
        num_prompts = len(completion_ids)
        print(
            f"vLLM teacher reasoning generation done - elapsed: {elapsed_time:.2f}s, prompts: {num_prompts}, tokens: {total_tokens}, speed: {total_tokens/elapsed_time:.1f} tok/s"
        )

        # Combine prompt + completion
        prompt_tokenized = self.processing_class(
            prompts_text,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            add_special_tokens=False,
        ).to(device)
        prompt_ids = prompt_tokenized.input_ids

        completion_ids_tensors = [torch.tensor(ids, device=device) for ids in completion_ids]
        padded_completions = pad(
            completion_ids_tensors, padding_value=self.processing_class.pad_token_id, padding_side="right"
        )

        reasoning_ids = torch.cat([prompt_ids, padded_completions], dim=1)

        return reasoning_ids

    def _sync_fsdp_params_to_vllm(self, module: nn.Module, prefix: str = "", visited=None):
        """Memory-efficient post-order traversal of FSDP modules to extract full parameters and sync with student vLLM."""
        if visited is None:
            visited = set()

        for child_name, child_module in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            # recurse into the child
            self._sync_fsdp_params_to_vllm(child_module, prefix=child_prefix, visited=visited)

        if isinstance(module, FSDP):
            with FSDP.summon_full_params(module, recurse=False, writeback=False):
                for param_name, param in module.named_parameters():
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    for extra in ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module."):
                        full_name = full_name.replace(extra, "")

                    if full_name in visited:
                        continue  # skip FSDP subtrees already traversed
                    visited.add(full_name)

                    if self.vllm_mode == "server" and self.accelerator.is_main_process:
                        self.vllm_client.update_named_param(full_name, param.data)
                    elif self.vllm_mode == "colocate":
                        llm_model = (
                            self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
                        )
                        llm_model.load_weights([(full_name, param.data)])

    def _move_model_to_vllm(self, base_model_only=False):
        """Synchronize student model weights to vLLM engine."""
        # For DeepSpeed ZeRO-3 and FSDP, we need to gather all parameters before operations
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        if zero_stage_3:
            import deepspeed

            gather_if_zero3 = deepspeed.zero.GatheredParameters
        else:
            gather_if_zero3 = nullcontext

        if self.vllm_mode == "colocate" and self.vllm_enable_sleep_mode:
            empty_cache()
            self.vllm_engine.wake_up(tags=["weights"])

        if is_peft_model(self.model):
            # With PEFT and FSDP/DeepSpeed ZeRO Stage 3, we must gather the full model at once before merging, as
            # merging adapters in a sharded manner is not supported.
            with gather_if_zero3(list(self.model.parameters())):
                if not base_model_only:
                    self.model.merge_adapter()

                # Update vLLM weights while parameters are gathered
                if self.is_fsdp_enabled:  # note if using FSDP, gather_if_zero3 is nullcontext
                    # Update vLLM weights while parameters are gathered
                    # For PEFT with FSDP we need to use the memory efficient post-order traversal
                    self._sync_fsdp_params_to_vllm(self.model)
                else:
                    # DeepSpeed ZeRO-3 with PEFT
                    for name, param in self.model.named_parameters():
                        # When using PEFT, we need to recover the original parameter name and discard some parameters
                        name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                        if self.model.prefix in name:
                            continue
                        # When module to save, remove its prefix and discard the original module
                        if "original_module" in name:
                            continue
                        name = name.replace("modules_to_save.default.", "")

                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = (
                                self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
                            )
                            llm_model.load_weights([(name, param.data)])
                # Unmerge adapters while parameters are still gathered
                if not base_model_only:
                    self.model.unmerge_adapter()
                # Parameters will automatically be repartitioned when exiting the context
        else:
            # For non-PEFT models, simply gather (if needed) and update each parameter individually.
            if self.is_fsdp_enabled:
                # use memory-efficient post-order traversal for FSDP
                self._sync_fsdp_params_to_vllm(self.model)
            else:
                # For DeepSpeed ZeRO-3, gather each parameter individually like GRPO trainer
                for name, param in self.model.named_parameters():
                    with gather_if_zero3([param]):
                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = (
                                self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
                            )
                            llm_model.load_weights([(name, param.data)])

        # Reset cache on vLLM
        if self.vllm_mode == "server" and self.accelerator.is_main_process:
            self.vllm_client.reset_prefix_cache()
        elif self.vllm_mode == "colocate":
            self.vllm_engine.reset_prefix_cache()

    def _wake_vllm_if_needed(self):
        if self.vllm_mode == "colocate" and self.vllm_enable_sleep_mode:
            empty_cache()
            self.vllm_engine.wake_up(tags=["kv_cache"])

    def _save_generation_outputs(self, step: int):
        """Save generation outputs to disk."""
        if not self.accelerator.is_main_process:
            return

        if len(self._generation_outputs_buffer) == 0:
            return

        import json
        from pathlib import Path

        # Create generations directory in output_dir
        generations_dir = Path(self.args.output_dir) / "generations"
        generations_dir.mkdir(parents=True, exist_ok=True)

        # Save to JSON file
        output_file = generations_dir / f"generations_step_{step}.json"

        output_data = {
            "step": step,
            "num_samples": len(self._generation_outputs_buffer),
            "generations": self._generation_outputs_buffer,
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print(f"\n{'='*80}")
        print(f"Saved {len(self._generation_outputs_buffer)} generation outputs to:")
        print(f"  {output_file}")
        print(f"{'='*80}\n")

        # Clear buffer after saving
        self._generation_outputs_buffer.clear()

    @profiling_decorator
    def _training_step_problem_brief(
        self, model: nn.Module, inputs: dict[str, torch.Tensor | Any], num_items_in_batch: int | None = None
    ) -> torch.Tensor:
        with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
            briefs = self._ensure_problem_briefs(unwrapped_model, inputs["problems"])

        if self.use_vllm:
            self._wake_vllm_if_needed()
            result = self._generate_on_policy_outputs_vllm(
                inputs, self.generation_config, self.processing_class.pad_token_id
            )
            generated_ids, generated_attention_mask, _, prompt_texts, completion_texts = result
        else:
            with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                result = self.generate_on_policy_outputs(
                    unwrapped_model,
                    inputs,
                    self.generation_config,
                    self.processing_class.pad_token_id,
                )
                generated_ids, generated_attention_mask, _ = result
            prompt_texts = self._decode_prompt_rows(
                inputs["student_prompts"],
                inputs.get("student_prompt_attention_mask"),
            )
            student_prompt_len = inputs["student_prompt_length"]
            completion_ids = generated_ids[:, student_prompt_len:]
            completion_texts = self.processing_class.batch_decode(
                completion_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )

        student_prompt_len = inputs["student_prompt_length"]
        generation_ids = generated_ids[:, student_prompt_len:]
        generation_attention_mask = generated_attention_mask[:, student_prompt_len:]

        teacher_inputs = self._build_brief_teacher_prompts(
            inputs["problems"],
            briefs,
            self.accelerator.device,
        )
        inputs.update(teacher_inputs)

        inputs["student_input_ids"] = generated_ids
        inputs["student_attention_mask"] = generated_attention_mask
        inputs["teacher_input_ids"] = torch.cat([inputs["teacher_prompts"], generation_ids], dim=1)
        inputs["teacher_attention_mask"] = torch.cat(
            [inputs["teacher_prompt_attention_mask"], generation_attention_mask],
            dim=1,
        )

        labels = generated_ids.clone()
        labels[:, :student_prompt_len] = -100
        labels[generated_attention_mask == 0] = -100
        inputs["labels"] = labels

        self._textual_logs["prompt"].extend(gather_object(prompt_texts))
        self._textual_logs["completion"].extend(gather_object(completion_texts))
        for problem, brief, prompt, completion in zip(
            inputs["problems"], briefs, prompt_texts, completion_texts, strict=True
        ):
            self._generation_outputs_buffer.append(
                {
                    "step": self.state.global_step,
                    "problem": problem,
                    "problem_brief": brief,
                    "prompt": prompt,
                    "completion": completion,
                }
            )

        loss = super().training_step(model, inputs, num_items_in_batch)
        self._save_problem_brief_intermediates(inputs, briefs, prompt_texts, completion_texts, loss)

        if (
            self.state.global_step > 0
            and self.state.global_step % self._generation_save_frequency == 0
            and self.accelerator.sync_gradients
        ):
            self._save_generation_outputs(self.state.global_step)

        loss_scalar = float(loss.detach())
        ga = max(1, int(self.args.gradient_accumulation_steps))
        self._on_policy_loss_total += loss_scalar
        self._on_policy_step_equiv += 1.0 / ga
        return loss

    @profiling_decorator
    def training_step(
        self, model: nn.Module, inputs: dict[str, torch.Tensor | Any], num_items_in_batch: int | None = None
    ) -> torch.Tensor:
        """
        Perform a training step with self-distillation.

        If reason_first=True:
        1. Generate teacher's reasoning about the solution
        2. Append reasoning to teacher prompt
        3. Generate completions from student prompts
        4. Compute JSD loss

        Otherwise:
        1. Generate completions from student prompts
        2. Construct full sequences for both student and teacher with the generation
        3. Compute JSD loss on the generation tokens
        """
        if self.use_problem_brief:
            return self._training_step_problem_brief(model, inputs, num_items_in_batch)

        on_policy = True

        # === REASONING PHASE (if enabled) ===
        if self.reason_first:
            print(f"\n{'='*80}")
            print("REASONING PHASE: Teacher analyzing solution...")
            print(f"{'='*80}\n")

            with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                # Generate teacher's reasoning
                teacher_reasoning_ids = self.generate_teacher_reasoning(
                    unwrapped_model,
                    inputs["teacher_reasoning_prompts"],
                    inputs.get("teacher_reasoning_attention_mask"),
                )

                # Decode reasoning
                reasoning_prompt_len = inputs["teacher_reasoning_prompt_length"]
                reasoning_completions = teacher_reasoning_ids[:, reasoning_prompt_len:]
                reasoning_texts = self.processing_class.batch_decode(
                    reasoning_completions, skip_special_tokens=True
                )

                # Occasionally print reasoning
                if random.random() < 0.01:
                    print(f"\n{'='*80}")
                    print(f"TEACHER REASONING SAMPLE (Step {self.state.global_step}):")
                    print(f"{'='*80}")
                    sample_idx = random.randint(0, len(reasoning_texts) - 1)
                    print(f"\n{'='*80}")
                    # Decode the prompt from token IDs to text
                    sample_prompt = self.processing_class.decode(
                        inputs["teacher_reasoning_prompts"][sample_idx], skip_special_tokens=False
                    )
                    print(f"PROMPT:\n{sample_prompt}")
                    print(f"\nReasoning:\n{reasoning_texts[sample_idx]}")
                    print(f"{'='*80}\n")

                # Update teacher prompts with reasoning
                # Construct: [teacher_reasoning_prompt][reasoning][transition_to_teaching]
                teacher_prompts_with_reasoning = torch.cat(
                    [
                        inputs["teacher_reasoning_prompts"],
                        reasoning_completions,
                        inputs["teacher_transition_tokens"],
                    ],
                    dim=1,
                )

                # Update inputs with new teacher prompts
                inputs["teacher_prompts"] = teacher_prompts_with_reasoning
                reasoning_completion_mask = torch.ones_like(reasoning_completions)
                reasoning_eos = self.reasoning_generation_config.eos_token_id
                if reasoning_eos is not None and reasoning_completions.shape[1] > 0:
                    reasoning_eos_ids = (
                        [reasoning_eos] if isinstance(reasoning_eos, int) else list(reasoning_eos)
                    )
                    is_reasoning_eos = torch.zeros_like(reasoning_completions, dtype=torch.bool)
                    for eos_id in reasoning_eos_ids:
                        is_reasoning_eos |= reasoning_completions.eq(eos_id)
                    reasoning_completion_mask = torch.cat(
                        [
                            torch.ones_like(is_reasoning_eos[:, :1], dtype=torch.long),
                            (~is_reasoning_eos[:, :-1]).cumprod(dim=1).long(),
                        ],
                        dim=1,
                    )
                teacher_attention_mask = torch.cat(
                    [
                        inputs["teacher_reasoning_attention_mask"],
                        reasoning_completion_mask,
                        torch.ones_like(inputs["teacher_transition_tokens"]),
                    ],
                    dim=1,
                )
                inputs["teacher_prompt_attention_mask"] = teacher_attention_mask
                inputs["teacher_prompt_length"] = teacher_prompts_with_reasoning.shape[1]

        # === GENERATION PHASE ===
        if self.use_vllm:
            self._wake_vllm_if_needed()
            result = self._generate_on_policy_outputs_vllm(
                inputs, self.generation_config, self.processing_class.pad_token_id
            )
            generated_ids, generated_attention_mask, _, prompt_texts, completion_texts = result
        else:
            with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                result = self.generate_on_policy_outputs(
                    unwrapped_model, inputs, self.generation_config, self.processing_class.pad_token_id
                )
                generated_ids, generated_attention_mask, _ = result
                # Decode for logging
                prompt_texts = self.processing_class.batch_decode(
                    inputs["student_prompts"], skip_special_tokens=False
                )
                student_prompt_len = inputs["student_prompt_length"]
                completion_ids = generated_ids[:, student_prompt_len:]
                completion_texts = self.processing_class.batch_decode(
                    completion_ids, skip_special_tokens=False
                )

        # Get batch-level student prompt length
        student_prompt_len = inputs["student_prompt_length"]

        # Extract generation part (same slice for all examples since prompts are padded)
        generation_ids = generated_ids[:, student_prompt_len:]

        # Construct student full sequence: [student_prompt][generation]
        inputs["student_input_ids"] = generated_ids
        inputs["student_attention_mask"] = generated_attention_mask

        # Construct teacher full sequence: [teacher_prompt][generation]
        teacher_prompts = inputs["teacher_prompts"]
        teacher_full_ids = torch.cat([teacher_prompts, generation_ids], dim=1)

        # Create attention mask for teacher
        generation_attention_mask = generated_attention_mask[:, student_prompt_len:]
        teacher_attention_mask = torch.cat(
            [inputs["teacher_prompt_attention_mask"], generation_attention_mask], dim=1
        )

        inputs["teacher_input_ids"] = teacher_full_ids
        inputs["teacher_attention_mask"] = teacher_attention_mask

        # Create labels for generation tokens
        # The prompts are left-padded to a common width. Mask that entire prefix;
        # masking only each unpadded length would expose trailing real prompt
        # tokens as labels for shorter examples.
        labels = generated_ids.clone()
        labels[:, :student_prompt_len] = -100
        labels[generated_attention_mask == 0] = -100

        inputs["labels"] = labels

        # Log prompt and completion texts
        self._textual_logs["prompt"].extend(gather_object(prompt_texts))
        self._textual_logs["completion"].extend(gather_object(completion_texts))

        # Collect generation outputs for saving
        for prompt, completion in zip(prompt_texts, completion_texts):
            self._generation_outputs_buffer.append(
                {"step": self.state.global_step, "prompt": prompt, "completion": completion}
            )

        # Occasionally print student's generation with 1% probability
        if random.random() < 0.01:
            print(f"\n{'='*80}")
            print(f"STUDENT GENERATION SAMPLE (Step {self.state.global_step}):")
            print(f"{'='*80}")
            sample_idx = random.randint(0, len(prompt_texts) - 1)
            print(f"\nPrompt:\n{prompt_texts[sample_idx]}")
            print(f"\nCompletion:\n{completion_texts[sample_idx]}")
            print(f"{'='*80}\n")

        loss = super().training_step(model, inputs, num_items_in_batch)

        # Save generation outputs every N steps
        if (
            self.state.global_step > 0
            and self.state.global_step % self._generation_save_frequency == 0
            and self.accelerator.sync_gradients
        ):
            self._save_generation_outputs(self.state.global_step)

        loss_scalar = float(loss.detach())
        ga = max(1, int(self.args.gradient_accumulation_steps))
        step_equiv = 1.0 / ga

        if on_policy:
            self._on_policy_loss_total += loss_scalar
            self._on_policy_step_equiv += step_equiv
        else:
            self._off_policy_loss_total += loss_scalar
            self._off_policy_step_equiv += step_equiv
        return loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "train" if self.model.training else "eval"
        metrics = {
            key: sum(val) / len(val) for key, val in self._metrics[mode].items()
        }  # average the metrics

        if mode == "train":
            device = self.accelerator.device if hasattr(self.accelerator, "device") else torch.device("cpu")
            # Track on/off-policy loss statistics
            vec = torch.tensor(
                [
                    self._on_policy_loss_total,
                    self._off_policy_loss_total,
                    self._on_policy_step_equiv,
                    self._off_policy_step_equiv,
                ],
                dtype=torch.float64,
                device=device,
            )

            # Sum across processes so we mirror Trainer's distributed reduction
            if (
                getattr(self.accelerator, "distributed_type", DistributedType.NO) != DistributedType.NO
                and dist.is_available()
                and dist.is_initialized()
            ):
                dist.all_reduce(vec, op=dist.ReduceOp.SUM)

            (
                on_sum,
                off_sum,
                on_eq,
                off_eq,
            ) = vec.tolist()

            # Compute category averages over the *same window* as Trainer's logs
            # (avoid div-by-zero if, e.g., no on-policy steps in the window)
            if on_eq > 0:
                logs["on_policy_loss"] = round(on_sum / on_eq, 4)
            if off_eq > 0:
                logs["off_policy_loss"] = round(off_sum / off_eq, 4)

            # Reset window accumulators after logging (just like Trainer resets its window)
            self._on_policy_loss_total = self._off_policy_loss_total = 0.0
            self._on_policy_step_equiv = self._off_policy_step_equiv = 0.0

        # This method can be called both in training and evaluation. When called in evaluation, the keys in `logs`
        # start with "eval_". We need to add the prefix "eval_" to the keys in `metrics` to match the format.
        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        super().log(logs, start_time)
        self._metrics[mode].clear()

        if (
            self.accelerator.is_main_process
            and self.log_completions
            and ((self.state.global_step % self.log_completion_steps) == 0)
        ):

            if self.args.report_to and "wandb" in self.args.report_to and wandb.run is not None:
                import pandas as pd

                table = {
                    "step": [str(self.state.global_step)] * len(self._textual_logs["prompt"]),
                    "prompt": self._textual_logs["prompt"],
                    "completion": self._textual_logs["completion"],
                }
                df = pd.DataFrame(table)
                if self.wandb_log_unique_prompts:
                    df = df.drop_duplicates(subset=["prompt"])
                if self.num_completions_to_print and len(df) > 0:
                    df = df.sample(n=self.num_completions_to_print, random_state=42)
                wandb.log({"completions": wandb.Table(dataframe=df)})
