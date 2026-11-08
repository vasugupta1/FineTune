from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig 



def _setup_model(model_name:str ) :
    model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3.1-8B",
    max_seq_length=2048,
    load_in_4bit=True,  # Enables QLoRA 4-bit memory reduction
    fast_inference=True,  # Enable fast vLLM-style inference if needed
    )
    return model, tokenizer

def main() -> None:
    model, tokenizer = _setup_model(model_name="unsloth/Phi-3.5-mini-instruct-bnb-4bit")
    model = FastLanguageModel.get_peft_mode(
        model = model 
        r = 
    )
    trainer = SFTTrainer(model )
    


if __name__ == "__main__":
    main()
