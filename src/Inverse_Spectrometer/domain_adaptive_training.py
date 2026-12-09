import torch
import torch.nn as nn
import numpy as np

from torch.utils.data import DataLoader
from dataset import SpectrometerDataSet, InMemoryDataset
from model import FeaturesExtractor, Discriminator, Regressor, DomainAdaptationModel

import pandas as pd
from torch.optim.lr_scheduler import ReduceLROnPlateau
from utils import argparser_setup, load_splitted_indices, set_seed, save_experiment_summary
from configs.config import Paths, Training_Default_configs
from pathlib import Path
import csv
from tqdm import tqdm

def infinite_loader(loader):
    """Restarts (and reshuffles) the loader whenever it runs out."""
    while True:
        for batch in loader:
            yield batch

def main():
    set_seed(Training_Default_configs.SEED)
    args = argparser_setup()
    batch_size = args.batchsize
    lr = args.learningrate
    num_epochs = args.epoch
    num_workers = args.numworkers
    weight_decay = args.weightdecay
    task = 3
    lam = 0.1

    output_folder_name = f"task{task}/batchsize_{batch_size}_lr_{lr}_epochs_{num_epochs}_numworkers_{num_workers}_weightdecay_{weight_decay}"
    output_path = Paths.OUTPUT_DIR/ output_folder_name
    Path(output_path).mkdir(parents=True, exist_ok=True)

    sim_split_indices = load_splitted_indices(splitted_indices_path=Paths.SIMULATION_SPLIT_INDICES_DIR)
    exp_split_indices = load_splitted_indices(splitted_indices_path=Paths.EXPERIMENT_SPLIT_INDICES_DIR)

    g = torch.Generator()
    g.manual_seed(42)
    sim_train_data_loader = DataLoader(InMemoryDataset(Paths.SIMULATION_DATA_DIR, sim_split_indices["train"], True),
                                batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, generator=g)
    sim_val_data_loader   = DataLoader(InMemoryDataset(Paths.SIMULATION_DATA_DIR, sim_split_indices["val"], False),
                                batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    exp_train_data_loader = DataLoader(InMemoryDataset(Paths.EXPERIMENT_DATA_DIR, exp_split_indices["train"], True),
                                batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, generator=g)
    exp_val_data_loader   = DataLoader(InMemoryDataset(Paths.EXPERIMENT_DATA_DIR, exp_split_indices["val"], False),
                                batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    exp_iter = infinite_loader(exp_train_data_loader)
    x, y = next(iter(sim_train_data_loader))
    input_shape, output_shape = tuple(x.shape[1:]), y.shape[-1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:",device)
    model = DomainAdaptationModel(input_shape, output_shape).to(device)
    
    features_extractor = model.features_extractor
    regressor = model.regressor
    discriminator = model.discriminator

    opt_D = torch.optim.AdamW(discriminator.parameters(),lr=lr, weight_decay=weight_decay)
    opt_ER = torch.optim.AdamW(list(features_extractor.parameters()) + list(regressor.parameters()),lr=lr, weight_decay=weight_decay)
    criterion_D = nn.BCELoss()
    criterion_ER = nn.MSELoss()

    best_val = float("inf")
    history = {k: [] for k in ["epoch", "mse", "loss_D", "loss_adv", "val_mse"]}
    for epoch in range(num_epochs):
        model.train()
        sums = dict(mse=0.0, loss_D=0.0, loss_adv=0.0); n = 0
        bar = tqdm(sim_train_data_loader, desc=f"Epoch {epoch}")
        for x_sim, y_sim in bar:
            x_exp = next(exp_iter)
            x_exp = x_exp[0] if isinstance(x_exp, (list, tuple)) else x_exp   # images only
            x_sim, y_sim, x_exp = x_sim.to(device), y_sim.to(device), x_exp.to(device)
            b = x_sim.size(0)

            # Step 1: discriminator only (extractor frozen)
            with torch.no_grad():
                f_sim, f_exp = features_extractor(x_sim), features_extractor(x_exp)
            d_sim, d_exp = discriminator(f_sim), discriminator(f_exp)
            loss_D = criterion_D(d_sim, torch.zeros_like(d_sim)) + criterion_D(d_exp, torch.ones_like(d_exp))
            opt_D.zero_grad(); loss_D.backward(); opt_D.step()

            # Step 2: extractor + regressor (flipped labels)
            f_sim, f_exp = features_extractor(x_sim), features_extractor(x_exp)
            loss_mse = criterion_ER(regressor(f_sim), y_sim)
            d_sim, d_exp = discriminator(f_sim), discriminator(f_exp)
            loss_adv = criterion_D(d_sim, torch.ones_like(d_sim)) + criterion_D(d_exp, torch.zeros_like(d_exp))
            loss_ER = loss_mse + lam * loss_adv
            opt_ER.zero_grad(); loss_ER.backward(); opt_ER.step()

            n += b
            sums["mse"] += loss_mse.item() * b
            sums["loss_D"] += loss_D.item() * b
            sums["loss_adv"] += loss_adv.item() * b
            bar.set_postfix({k: f"{v / n:.4f}" for k, v in sums.items()})

        # validation on sim val
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in sim_val_data_loader:
                x, y = x.to(device), y.to(device)
                val_loss += criterion_ER(regressor(features_extractor(x)), y).item() * x.size(0)
        val_loss /= len(sim_val_data_loader.dataset)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), output_path / "best_model.pt")

        history["epoch"].append(epoch)
        history["mse"].append(sums["mse"] / n)
        history["loss_D"].append(sums["loss_D"] / n)
        history["loss_adv"].append(sums["loss_adv"] / n)
        history["val_mse"].append(val_loss)
        print(f"epoch {epoch}: mse {history['mse'][-1]:.4f}  D {history['loss_D'][-1]:.4f}  "
              f"adv {history['loss_adv'][-1]:.4f}  val {val_loss:.4f}")

    pd.DataFrame(history).to_csv(output_path / "train_val_loss.csv", index=False)

if __name__=="__main__":
    main()
