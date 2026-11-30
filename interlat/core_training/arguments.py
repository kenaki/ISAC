from dataclasses import dataclass, field
from typing import Optional
import transformers

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(
        # default="Qwen/Qwen2.5-7B"
        # default="Qwen/Qwen2.5-0.5B"
        # default="meta-llama/Meta-Llama-3.1-8B"
        default = "Interlat_preview/models/Qwen2.5-0.5B"
        )
    trust_remote_code: bool = field(
        default=False,
        metadata={
            "help": "Whether or not to allow for custom models defined on the Hub in their own modeling files"
        },
    )
    padding_side: str = field(
        default="right", metadata={"help": "The padding side in tokenizer"}
    )
    # Prepended hidden state arguments
    prepended_length: int = field(
        default=800,
        metadata={"help": "Length of prepended hidden states"}
    )
    prepended_hidden_state_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to prepended hidden state file (.pt or .npy)"}
    )
    prepended_learnable: bool = field(
        default=False,  # Changed to default False
        metadata={"help": "Whether prepended hidden state is learnable during training"}
    )
    prepend_position: str = field(
        default="first_human",
        metadata={"help": "Where to prepend: 'start' or 'first_human'"}
    )
    plan_similarity_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for plan similarity loss"}
    )
    random_contrast_weight: float = field(
        default=2.0,
        metadata={"help": "Weight for random contrast loss"}
    )
    baseline_mode: str = field(
        default="none",
        metadata={"help": "ISAC: 'none' = Interlat latent training; 'cot' = text-plan actor (paper's CoT (full)); "
                          "'no_cot' = no-plan actor (paper's No-CoT). Baselines train with cross-entropy only."}
    )
    pure_channel_prob: float = field(
        default=0.0,
        metadata={"help": "ISAC both-channel training: probability that an example's message slot is ALL text "
                          "(mix ratio 0.0), and the same probability that it is ALL latent (1.0). The rest use the "
                          "released 0.1-0.9 mix. 0 = released behaviour, unchanged."}
    )
    stop_at_step: int = field(
        default=0,
        metadata={"help": "ISAC: stop after this optimizer step while keeping the LR schedule of the full run "
                          "(num_train_epochs). 0 = off."}
    )
    pure_text_prob: float = field(
        default=-1.0,
        metadata={"help": "ISAC: probability that an example's slot is ALL text. -1 = use pure_channel_prob."}
    )
    pure_latent_prob: float = field(
        default=-1.0,
        metadata={"help": "ISAC: probability that an example's slot is ALL latent. -1 = use pure_channel_prob."}
    )
    sep_mode: str = field(
        default="js",
        metadata={"help": "ISAC separation loss. 'js' = released: max(0, 0.69 - JS(right, wrong)), wrong pass frozen. "
                          "'ce_margin' = max(0, sep_margin - (CE_wrong - CE_right)) on the expert actions, gradient "
                          "through both passes, wrong latent used whole (no cut/tile), fixed weight sep_weight."}
    )
    sep_margin: float = field(
        default=0.05,
        metadata={"help": "ISAC, sep_mode=ce_margin: required cross-entropy gap in nats per supervised token."}
    )
    sep_weight: float = field(
        default=0.5,
        metadata={"help": "ISAC, sep_mode=ce_margin: fixed weight of the separation term."}
    )
    mix_order: str = field(
        default="released",
        metadata={"help": "ISAC token-to-latent curriculum. 'released' = the released code: latent states first, "
                          "plan-token tail after, latent share 0.1-0.9 (plus pure_*_prob if set). 'paper' = paper "
                          "Sec. 3.2: r uniform over {0, 0.1, ..., 1.0}, plan tokens e_1..e_floor(rL) first, latent "
                          "states after; all-text and all-latent slots each 1 in 11. Do not combine 'paper' with "
                          "pure_channel_prob / pure_text_prob / pure_latent_prob."}
    )
    PE_fuse: bool = field(
        default=False,
    )


@dataclass
class DataArguments:
    data_path: str = field(
        default='Interlat_preview/datasets/alfworld_sft.json',
        metadata={"help": "Path to the training data."}
    )
    eval_data_path: str = field(
        default=None, metadata={"help": "Path to the evaluation data."}
    )
    lazy_preprocess: bool = False
    eval_ratio: float = field(
        default=0.01,
        metadata={"help": "When eval_data_path is None, take this ratio from train as eval set."}
    )
    hidden_data: str = field(
        # default='your_dataset'
        # default="recommend_gul_mdl/alfword_hidden_state"
        default='pailitao_v100/alfworld_qwen05B_hidden'
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    # Basics
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(default=3800)

    # DataLoader
    dataloader_num_workers: int = field(default=8)
    dataloader_pin_memory: bool = field(default=True)
    dataloader_prefetch_factor: int = field(default=None)
    eval_steps: int = field(
        default=500,
        metadata={"help": "Run evaluation every X steps."}
    )
    save_steps: int = field(
        default=100,
        metadata={"help": "Save checkpoint every X steps."}
    )
    logging_steps: int = field(
        default=20,
        metadata={"help": "Log every X steps."}
    )
    save_total_limit: int = field(
        default=20,
        metadata={"help": "Max number of checkpoints to keep."}
    )
    metric_for_best_model: str = field(
        default="eval_loss",
        metadata={"help": "Metric name used to select best checkpoint."}
    )
    greater_is_better: bool = field(
        default=False,
        metadata={"help": "True if a higher metric is better."}
    )

    # Early stopping (new)
    early_stopping_patience: int = field(
        default=100,
        metadata={"help": "Number of eval rounds with no improvement before stopping."}
    )
    early_stopping_threshold: float = field(
        default=0.0,
        metadata={"help": "Minimal improvement to be considered as better."}
    )
