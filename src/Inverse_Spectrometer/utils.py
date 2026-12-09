import argparse
from configs.config import Training_Default_configs
import numpy as np
import pandas as pd
import random
import torch
import csv
from pathlib import Path

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def argparser_setup():
    parser = argparse.ArgumentParser(prog="Set Up Traning Hyperparameters")
    parser.add_argument("-lr", "--learningrate", type=float, default=Training_Default_configs.LEARNING_RATE,help="Set the Learning rate for Training process!")
    parser.add_argument("-bs", "--batchsize", type=int, default=Training_Default_configs.BATCH_SIZE, help="Set the batch size for Training process!")
    parser.add_argument("-e", "--epoch", type=int, default=Training_Default_configs.NUM_EPOCHS, help="Set the number of epoch for Training process!")
    parser.add_argument("-wd", "--weightdecay", type=float, default=Training_Default_configs.WEIGHT_DECAY, help="Set the Weight Decay for AdamW optimiser!")
    parser.add_argument("-nw", "--numworkers", type=int, default=Training_Default_configs.NUM_WORKERS, help="Set the Num worker for AdamW optimiser!")
    parser.add_argument("-t", "--task", type=int, choices=[1,2,3], default=1, help="Define which task we working on")
    return parser.parse_args()

def load_splitted_indices(splitted_indices_path):
    return np.load(splitted_indices_path)

def find_best_model(summerize_path):
    df = pd.read_csv(summerize_path)
    best_idx = df["best_val_loss"].idxmin()
    best_setup = df.iloc[best_idx]
    best_setup_dict = {
        "experiment": best_setup["experiment"],
        "batch_size": best_setup["batch_size"],
        "learning_rate": best_setup["learning_rate"],
        "num_epochs": best_setup["num_epochs"],
        "num_workers": best_setup["num_workers"],
        "weight_decay": best_setup["weight_decay"]
    }
    return best_setup_dict

def save_experiment_summary(results, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.exists()

    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results.keys())

        if not file_exists:
            writer.writeheader()

        writer.writerow(results)