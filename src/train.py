import torch
from unsloth import FastModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments, set_seed
from src.config import settings
import structlog

logger = structlog.get_logger()
set_seed(settings.SEED)

def main():
    logger.info("Initializing Unsloth FastModel setup...")
    model, tokenizer = FastModel.from_pretrained(
        model_name=settings.MODEL_NAME,
        max_seq_length=settings.MAX_SEQ_LENGTH,
        load_in_4bit=False,
    )

    logger.info("Applying LoRA Adapter configurations...")
    model = FastModel.get_peft_model(
        model,
        r=settings.LORA_R,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=settings.LORA_ALPHA,
        lora_dropout=0, # 0 is optimized inside Unsloth kernels
        bias="none",
        use_gradient_checkpointing="unsloth", # Crucial Unsloth string flag
        random_state=settings.SEED,
    )

    logger.info("Loading training dataset...")
    dataset = load_dataset("FreedomIntelligence/medical-o1-reasoning-SFT", split="train")

    # Formatting using Gemma 4 chat template style guidelines
    def formatting_prompts_func(examples):
        inputs       = examples["Question"]
        cots         = examples["Complex_CoT"]
        outputs      = examples["Response"]
        texts = []
        for input_text, cot, output_text in zip(inputs, cots, outputs):
            text = f"<bos><start_of_turn>user\n{input_text}<end_of_turn>\n<start_of_turn>model\nReasoning: {cot}\nAnswer: {output_text}<end_of_turn>"
            texts.append(text)
        return { "text" : texts }

    formatted_dataset = dataset.map(formatting_prompts_func, batched=True)

    logger.info("Configuring SFTTrainer arguments...")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=formatted_dataset,
        dataset_text_field="text",
        max_seq_length=settings.MAX_SEQ_LENGTH,
        dataset_num_proc=2,
        packing=False, # True can speed up if short inputs, False is safer for CoT sequences
        args=TrainingArguments(
            per_device_train_batch_size=settings.BATCH_SIZE,
            gradient_accumulation_steps=settings.GRADIENT_ACCUMULATION_STEPS,
            warmup_ratio=0.05,
            num_train_epochs=settings.NUM_EPOCHS,
            learning_rate=settings.LEARNING_RATE,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=settings.SEED,
            output_dir=settings.OUTPUT_DIR,
            save_steps=200,
            save_total_limit=2
        ),
    )

    logger.info("Starting training execution pipeline...")
    trainer_stats = trainer.train()
    logger.info("Training complete!", runtime=trainer_stats.metrics)

    logger.info("Saving trained adapter weights locally...")
    model.save_pretrained("lora_medical_adapter")
    tokenizer.save_pretrained("lora_medical_adapter")

if __name__ == "__main__":
    main()