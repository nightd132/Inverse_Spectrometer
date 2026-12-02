import torch
import torch.nn as nn
import numpy as np

from torch.utils.data import DataLoader
from dataset import SpectrometerDataSet, InMemoryDataset
from model import RegressionModel

import pandas as pd
from torch.optim.lr_scheduler import ReduceLROnPlateau
from utils import argparser_setup, load_splitted_indices, set_seed
from configs.config import Paths, Training_Default_configs
from pathlib import Path
import csv
from tqdm import tqdm

def save_experiment_summary(results, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.exists()

    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results.keys())

        if not file_exists:
            writer.writeheader()

        writer.writerow(results)

def main():
    set_seed(Training_Default_configs.SEED)
    args = argparser_setup()
    batch_size = args.batchsize
    lr = args.learningrate
    num_epochs = args.epoch
    num_workers = args.numworkers
    weight_decay = args.weightdecay
    task = args.task

    output_folder_name = f"task{task}/batchsize_{batch_size}_lr_{lr}_epochs_{num_epochs}_numworkers_{num_workers}_weightdecay_{weight_decay}"
    output_path = Paths.OUTPUT_DIR/ output_folder_name
    Path(output_path).mkdir(parents=True, exist_ok=True)

    split_indices = load_splitted_indices(splitted_indices_path=Paths.SIMULATION_SPLIT_INDICES_DIR)
    g = torch.Generator()
    g.manual_seed(42)
    train_data_loader = DataLoader(InMemoryDataset(Paths.SIMULATION_DATA_DIR, split_indices["train"], True),
                               batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, generator=g)
    val_data_loader   = DataLoader(InMemoryDataset(Paths.SIMULATION_DATA_DIR, split_indices["val"], False),
                                batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)


    x, y = next(iter(train_data_loader))
    input_shape, output_shape = tuple(x.shape[1:]), y.shape[-1]
    
    model = RegressionModel(input_shape=input_shape,output_shape=output_shape)
    optimizer = torch.optim.AdamW(model.parameters(),lr=lr, weight_decay=weight_decay)
    lr_scheduler = ReduceLROnPlateau(optimizer=optimizer)
    criterion = nn.MSELoss()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.to(device)
    best_val = float("inf")

    best_model_output_path = output_path / "best_model.pt"
    train_val_loss_path = output_path / "train_val_loss.csv"
    train_val_loss = {}
    train_val_loss["epoch"] = []
    train_val_loss["train_loss"] = []
    train_val_loss["val_loss"] = []

    for epoch in range(num_epochs):
        model.train()
        progress_bar = tqdm(train_data_loader, desc="Training")
        train_loss = 0.0
        num_samples = 0
        for x, y in progress_bar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            batchsize = x.size(0)
            train_loss += loss.item() * batchsize
            num_samples += batch_size

            progress_bar.set_postfix(
                loss=f"{train_loss / num_samples:.6f}"
            )
        train_loss /= len(train_data_loader.dataset)

        model.eval()
        progress_bar = tqdm(val_data_loader, desc="Evaluation")
        val_loss = 0.0
        num_samples = 0
        with torch.no_grad():
            for x, y in progress_bar:
                x, y = x.to(device), y.to(device)
                batchsize = x.size(0)
                val_loss += criterion(model(x), y).item() * batchsize
                num_samples+=batch_size
                progress_bar.set_postfix(
                    loss = f"{val_loss/num_samples:.6f}"
                )
        val_loss /= len(val_data_loader.dataset)

        lr_scheduler.step(val_loss)
        
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), best_model_output_path)
        print(f"epoch {epoch}: train {train_loss:.4f}  val {val_loss:.4f}")
        train_val_loss["epoch"].append(epoch)
        train_val_loss["train_loss"].append(train_loss)
        train_val_loss["val_loss"].append(val_loss)
    df = pd.DataFrame(train_val_loss)
    df.to_csv(train_val_loss_path)
    best_idx = df["val_loss"].idxmin()
    best_result_of_each_setup_path = Paths.OUTPUT_DIR/ f"task{task}" / Paths.SUMMERIZE_RESULTS_NAME
    results = {
        "experiment": output_folder_name,
        "batch_size": batch_size,
        "learning_rate": lr,
        "num_epochs": num_epochs,
        "num_workers": num_workers,
        "weight_decay": weight_decay,
        "best_at_epoch": df["epoch"][best_idx],
        "best_val_loss": df["val_loss"][best_idx]
    }
    save_experiment_summary(results, best_result_of_each_setup_path)
        
if __name__=="__main__":
    main()