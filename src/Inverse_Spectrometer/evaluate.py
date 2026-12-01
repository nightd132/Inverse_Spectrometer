import torch
import torch.nn as nn
import numpy as np

from torch.utils.data import DataLoader
from dataset import SpectrometerDataSet
from model import RegressionModel
from data_preprocessing import train_val_test_indices_split
import h5py
import pandas as pd
from torch.optim.lr_scheduler import ReduceLROnPlateau

def main():
    exp_path = "data/project2_experiment_norm16bin.h5"
    sim_path = "data/project2_simulation_103k_norm16bin.h5"

    len_exp, len_sim = 0, 0
    with h5py.File(exp_path, "r") as f:
        len_exp = len(f["X"])
        input_shape = f["X"][0].shape
        output_shape = f["Y"][0].shape[0]
    with h5py.File(sim_path, "r") as f:
        len_sim = len(f["X"])

    print("Splitting ...")
    split_indices = train_val_test_indices_split(len_sim)
    test_indices = split_indices["test"]
    print("Dataloading ...")
    test_data_loader  = DataLoader(SpectrometerDataSet(sim_path, test_indices),
                                    batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    x, y = next(iter(test_data_loader))
    input_shape, output_shape = tuple(x.shape[1:]), y.shape[-1]
    print("Model loading ...")
    model = RegressionModel(input_shape=input_shape,output_shape=output_shape)
    model.load_state_dict(torch.load("output/best_model.pt"))
    criterion = nn.MSELoss()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print("Start evaluating ...")
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for x, y in test_data_loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            test_loss += loss.item() * x.size(0)
    test_loss /= len(test_indices)
    print(f"Test Loss: {test_loss}")

if __name__ == "__main__":
    main()