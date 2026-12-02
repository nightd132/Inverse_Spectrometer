import torch
import torch.nn as nn
import pandas as pd
import numpy as np

from pathlib import Path
from torch.utils.data import DataLoader

from dataset import SpectrometerDataSet, InMemoryDataset
from model import RegressionModel

from utils import load_splitted_indices, find_best_model
from configs.config import Paths
import h5py
import argparse

def argparser_setup():
    parser = argparse.ArgumentParser(prog="Choose evaluate task and dataset")
    parser.add_argument("-t", "--task", type=int, choices=[1,2,3], default=1, help="Define which task we working on.")
    parser.add_argument("-ds", "--dataset", type=str, choices=["exp", "sim"], default="sim", help="Choose the dataset use for evaluating.")
    return parser.parse_args()

def main():
    argparser = argparser_setup()
    task = argparser.task
    dataset = argparser.dataset

    best_setup_dict = find_best_model(Paths.OUTPUT_DIR/ f"task{task}"/Paths.SUMMERIZE_RESULTS_NAME)

    batch_size = int(best_setup_dict["batch_size"])
    num_workers = int(best_setup_dict["num_workers"])
    experiment = best_setup_dict["experiment"]
    best_experiment_dir = Paths.OUTPUT_DIR / experiment / "best_model.pt"
    if dataset == "sim":
        split_indices = load_splitted_indices(
            Paths.SIMULATION_SPLIT_INDICES_DIR
        )
    
        test_indices = split_indices["test"]
    
        test_data_loader = DataLoader(
            InMemoryDataset(Paths.SIMULATION_DATA_DIR, test_indices, False),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        output_path = Paths.OUTPUT_DIR / f"task{task}"/ "sim_test_predictions.csv"
    elif dataset == "exp":
        with h5py.File(Paths.EXPERIMENT_DATA_DIR) as f:
            len_exp = len(f["X"])
        test_indices = [i for i in range(len_exp)]
        test_data_loader = DataLoader(
            InMemoryDataset(Paths.EXPERIMENT_DATA_DIR, test_indices, False),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        output_path = Paths.OUTPUT_DIR / f"task{task}"/ "exp_test_predictions.csv"

    x, y = next(iter(test_data_loader))

    input_shape = tuple(x.shape[1:])
    output_shape = y.shape[-1]

    print("Model loading ...")

    model = RegressionModel(
        input_shape=input_shape,
        output_shape=output_shape
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.load_state_dict(
        torch.load(best_experiment_dir, map_location=device)
    )

    model.to(device)

    criterion = nn.MSELoss()

    print("Start evaluating ...")

    model.eval()

    test_loss = 0.0

    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for x, y in test_data_loader:

            x = x.to(device)
            y = y.to(device)

            predictions = model(x)

            loss = criterion(predictions, y)

            test_loss += loss.item() * x.size(0)

            # Collect predictions and ground truth
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    test_loss /= len(test_indices)

    print(f"Test Loss: {test_loss:.6f}")

    # Combine batches
    predictions = np.concatenate(all_predictions, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    # Calculate errors
    errors = predictions - targets

    # Create DataFrame
    df = pd.DataFrame({
        "target_x": targets[:, 0],
        "target_y": targets[:, 1],
        "target_z": targets[:, 2],

        "pred_x": predictions[:, 0],
        "pred_y": predictions[:, 1],
        "pred_z": predictions[:, 2],

        "err_x": errors[:, 0],
        "err_y": errors[:, 1],
        "err_z": errors[:, 2],
    })

    # Save CSV

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    print(f"Predictions saved to: {output_path}")


if __name__ == "__main__":
    main()