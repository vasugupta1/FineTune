from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig 
from models import Config

def _setup_model(config: Config):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.model_name,
        max_seq_length=config.max_seq_length,
        load_in_4bit=config.load_in_4bit,  # Enables QLoRA 4-bit memory reduction
        fast_inference=config.fast_inference,  # Enable fast vLLM-style inference if needed
    )
    return model, tokenizer


def main() -> None:
    config = Config.from_env()
    
    print(f"Loading model: {config.model_name}")
    model, tokenizer = _setup_model(config=config)


if __name__ == "__main__":
    main()
