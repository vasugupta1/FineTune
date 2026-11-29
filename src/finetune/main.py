from pathlib import Path
from trl import SFTTrainer, SFTConfig 
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, TaskType
import torch

from finetune.metric_callback import ProgressMetricsCallback


DATASET_DIR = Path(__file__).resolve().parent / "dataset" / "datasets" / "sca_dataset"

DATA_FILES = {
    "train": str(DATASET_DIR / "train_sft.jsonl"),
    "validation": str(DATASET_DIR / "val_sft.jsonl"),
    "test": str(DATASET_DIR / "test_sft.jsonl")
}


def bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=[
            "lm_head",
            "per_layer_model_projection",
            "per_layer_input_gate",
            "per_layer_projection",
            "embedding_projection",
            "vision_tower",
            "audio_tower",
            "embed_vision",
            "embed_audio",
        ],
    )

def load_data():
    train_ds = load_dataset("json", data_files=DATA_FILES["train"], split="train")
    val_ds = load_dataset("json", data_files=DATA_FILES["validation"], split="train")
    return train_ds, val_ds

def sft_config():
    return SFTConfig(
        output_dir="./results/sca-v1",

        max_length=2048,
        num_train_epochs=20,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2, 
        gradient_accumulation_steps=32,

        learning_rate=1e-4,
        lr_scheduler_type="cosine",

        weight_decay=0.05,
        max_grad_norm=0.3,

        bf16=True,

        logging_steps=5,
        logging_first_step=True,
        logging_nan_inf_filter=False,

        eval_strategy="steps",
        eval_steps=5,

        save_strategy="steps",
        save_steps=50,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",

        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        model_init_kwargs={
            "quantization_config": bnb_config(),
            "dtype": torch.bfloat16,
            "device_map": "auto",
            "attn_implementation": "eager",
        },
    )


def peft_config() -> LoraConfig:
    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$",
    )

def sft_tokenizer(model_name:str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

def sft_trainer(model_name: str, tokenizer):
    train_ds, val_ds = load_data()

    trainer = SFTTrainer(
        model=model_name,
        args=sft_config(),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config(),
        callbacks=[ProgressMetricsCallback()],
    )
    return trainer

def main() -> None:
    model_name = "google/gemma-4-E4B-it"
    tokenizer : AutoTokenizer = sft_tokenizer(model_name)
    trainer : SFTTrainer = sft_trainer(model_name, tokenizer)
    trainer.train()
    save_path = "./results/sca-v1/best-adapter"
    trainer.save_model(save_path)
    tokenizer.save_pretrained(save_path)




if __name__ == "__main__":
    print("starting main function")
    main()
