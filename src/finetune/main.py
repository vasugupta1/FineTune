from trl import SFTTrainer, SFTConfig 
from models import Config
from datasets import load_dataset

# def _load_dataset():
#     def format_prompts(batch):    
#     dataset = load_dataset("json", data_files= {
#         "train": "dataset/datasets/sca_dataset/train_sft.jsonl",
#         "validation": "dataset/datasets/sca_dataset/val_sft.jsonl"
#     })

def sft_config():
    return SFTConfig(
        output_dir="./results/sca-v1",
        dataset_text_field="text",
        num_train_epochs=20,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=8,

        learning_rate=1e-4,
        lr_scheduler_type="cosine",

        weight_decay=0.05,
        max_grad_norm=0.3,

        bf16=True ,

        logging_steps=5,
        logging_first_step=True,

        eval_strategy="steps",
        eval_steps=5,

        save_strategy="steps",
        save_steps=50,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",

        gradient_checkpointing=True,
        gradient_checkpointing_kwargs = {"use_reentrant": False }
        optim="paged_adam_8bit"
    )

def stf_trainer(model_name: str ):
    trainer = SFTTrainer(
        model = model_name
    )

def training_loop():
    pass 



def main() -> None:
    config = Config.from_env()
    
    # print(f"Loading model: {config.model_name}")
    # model, tokenizer = _setup_model(config=config)


if __name__ == "__main__":
    main()
