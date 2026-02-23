"""Configuration for Smart Product Pricing pipeline."""


class Config:
    DATASET_FOLDER = "dataset/"
    EMBEDDINGS_FOLDER = "embeddings/"
    CHECKPOINT_FOLDER = "checkpoints/"

    LLAVA_MODEL_ID = "llava-hf/llava-1.5-7b-hf"
    EMBEDDING_DIM = 4096

    STAGE_B_MODEL = "google/flan-t5-base"
    STAGE_B_MAX_OUTPUT_TOKENS = 150
    MAX_FINAL_TEXT_WORDS = 400

    MLP_HIDDEN_DIMS = [2048, 1024, 512, 256, 128]
    DROPOUT_RATE = 0.3

    BATCH_SIZE = 32
    NUM_WORKERS = 4
    MAX_EPOCHS = 100
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4

    VAL_SPLIT = 0.15

    LOSS_TYPE = "hybrid"
    LOSS_ALPHA = 0.7
    EPSILON_DENOM = 1e-8
    EPSILON_ABS = 1e-6

    USE_LOG_PRICE = True
    LOG_OFFSET = 1.0

    LR_SCHEDULER = "cosine"
    WARMUP_EPOCHS = 5

    PATIENCE = 15
    MIN_DELTA = 0.001

    USE_TWO_STAGE_PREPROCESSING = True
    LLAVA_BATCH_SIZE = 32
    STAGE_B_BATCH_SIZE = 128
    NUM_DOWNLOAD_WORKERS = 64
