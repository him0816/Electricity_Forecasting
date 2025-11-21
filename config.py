import os

class Config:
    # Data Paths
    DATA_PATH = 'data/india_monthly_electricity.csv'
    PROCESSED_DATA_DIR = 'data/processed'
    MODEL_DIR = 'models'
    
    # Data Processing
    SEQUENCE_LENGTH = 12  # Input window size (e.g., 12 months)
    TARGET_COLUMN = 'Value'
    DATE_COLUMN = 'Date'
    STATE_COLUMN = 'State'
    USE_LOG_TRANSFORM = True
    
    # Split Dates (Time-Based Split)
    TRAIN_END_DATE = '2024-01-01'
    VAL_END_DATE = '2024-07-01'
    
    # Model Hyperparameters
    INPUT_SIZE = 1
    HIDDEN_SIZE = 50
    NUM_LAYERS = 2
    OUTPUT_SIZE = 1
    EXOG_SIZE = 1  # Month
    
    # Training
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 100
    PATIENCE = 10
    
    # Reproducibility
    SEED = 42

    @classmethod
    def get_run_name(cls):
        return f"lstm_seq{cls.SEQUENCE_LENGTH}_hidden{cls.HIDDEN_SIZE}_log{cls.USE_LOG_TRANSFORM}"
