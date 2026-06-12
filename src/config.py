from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    MODEL_NAME: str = "unsloth/gemma-4-E2B-it"
    MAX_SEQ_LENGTH: int = 2048
    LORA_R: int = 16
    LORA_ALPHA: int = 16
    LEARNING_RATE: float = 2e-4
    BATCH_SIZE: int = 2
    GRADIENT_ACCUMULATION_STEPS: int = 4
    NUM_EPOCHS: int = 1
    SEED: int = 3407
    OUTPUT_DIR: str = "./outputs"

    class Config:
        env_file = ".env"

settings = Settings()