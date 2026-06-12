import torch
from unsloth import FastModel
from datasets import load_dataset
from src.config import settings
import structlog

logger = structlog.get_logger()

def run_baseline_evaluation():
    logger.info("Loading base model for evaluation", model=settings.MODEL_NAME)
    
    model, tokenizer = FastModel.from_pretrained(
        model_name=settings.MODEL_NAME,
        max_seq_length=settings.MAX_SEQ_LENGTH,
        load_in_4bit=False,
    )
    FastModel.for_inference(model) # Enable 2x faster inference natively
    
    # Load a slice of the dataset
    logger.info("Loading evaluation data slice...")
    ds = load_dataset("FreedomIntelligence/medical-o1-reasoning-SFT", split="train")
    
    # Grab a small sample for baseline evaluation (e.g., last 10 samples)
    eval_slice = ds.select(range(len(ds) - 10, len(ds)))
    
    for i, example in enumerate(eval_slice):
        question = example["Question"]
        logger.info(f"Evaluating Sample {i+1}", question=question[:100] + "...")
        
        inputs = tokenizer(
            [f"<bos><start_of_turn>user\n{question}<end_of_turn>\n<start_of_turn>model\n"],
            return_tensors="pt"
        ).to("cuda")
        
        outputs = model.generate(**inputs, max_new_tokens=256)
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print(f"\n--- SAMPLE {i+1} BASELINE GENERATION ---")
        print(response)
        print("-" * 40)

if __name__ == "__main__":
    run_baseline_evaluation()