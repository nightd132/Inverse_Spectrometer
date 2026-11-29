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

    split_indices = train_val_test_indices_split(len_sim)
    train_data_loader = DataLoader(SpectrometerDataSet(sim_path, split_indices["train"]),
                               batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
    val_data_loader   = DataLoader(SpectrometerDataSet(sim_path, split_indices["val"]),
                                batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    test_data_loader  = DataLoader(SpectrometerDataSet(sim_path, split_indices["test"]),
                                batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    x, y = next(iter(train_data_loader))
    input_shape, output_shape = tuple(x.shape[1:]), y.shape[-1]
    model = RegressionModel(input_shape=input_shape,output_shape=output_shape)
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3, weight_decay=0.01)
    lr_scheduler = ReduceLROnPlateau(optimizer=optimizer)
    criterion = nn.MSELoss()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.to(device)
    num_epochs = 100
    best_val = float("inf")

    best_model_output_path = "output/best_model.pt"
    train_val_loss_path = "output/train_val_loss.csv"
    train_val_loss = {}
    train_val_loss["epoch"] = []
    train_val_loss["train_loss"] = []
    train_val_loss["val_loss"] = []

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for x, y in train_data_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(train_data_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_data_loader:
                x, y = x.to(device), y.to(device)
                val_loss += criterion(model(x), y).item() * x.size(0)
        val_loss /= len(val_data_loader.dataset)

        lr_scheduler.step()
        
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), best_model_output_path)
        print(f"epoch {epoch}: train {train_loss:.4f}  val {val_loss:.4f}")
        train_val_loss["epoch"].append(epoch)
        train_val_loss["train_loss"].append(train_loss)
        train_val_loss["val_loss"].append(val_loss)

    df = pd.DataFrame(train_val_loss)
    df.to_csv(train_val_loss_path)
        
if __name__=="__main__":
    main()