from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

class Paths:
    DATA_DIR = Path("/vol/tmp/feueforp")
    OUTPUT_DIR = PROJECT_ROOT / "output"
    EXPERIMENT_DATA_DIR = DATA_DIR / "project2_experiment_norm16bin.h5"
    SIMULATION_DATA_DIR = DATA_DIR/ "project2_simulation_103k_norm16bin.h5"
    SIMULATION_SPLIT_INDICES_DIR = Path("/data")/ "simulation_split_indices.npz"
    EXPERIMENT_SPLIT_INDICES_DIR = Path("/data")/ "experiment_split_indices.npz"
    SUMMERIZE_RESULTS_NAME = "summerized_result.csv"

class Training_Default_configs:
    SEED = 42
    BATCH_SIZE = 64
    NUM_EPOCHS = 100
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 0.01
    NUM_WORKERS = 4
    PIN_MEMORY = True